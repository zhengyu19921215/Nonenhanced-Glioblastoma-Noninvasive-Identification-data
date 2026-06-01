import numpy as np
import pandas as pd
import joblib
from scipy.stats import levene, ttest_ind
from sklearn.preprocessing import StandardScaler
from kydavra import MUSESelector,PointBiserialCorrSelector,LassoSelector,ChiSquaredSelector,PointBiserialCorrSelector
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split #分割训练集和验证集
from sklearn.ensemble import RandomForestClassifier #导入随机森林分类器
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report,plot_confusion_matrix


def select_feature(gbm_data_train,lgg_data_train,test_file,model_path,random_state=2023):
    counts = 0
    columns_index =[]
    for column_name in gbm_data_train.columns[1:]:
        if levene(gbm_data_train[column_name], lgg_data_train[column_name])[1] > 0.05:
            if ttest_ind(gbm_data_train[column_name],lgg_data_train[column_name],equal_var=True)[1] < 0.05:
                columns_index.append(column_name)
        else:
            if ttest_ind(gbm_data_train[column_name],lgg_data_train[column_name],equal_var=False)[1] < 0.05:
                columns_index.append(column_name)

    print("T检验筛选后剩下的特征数：{}个".format(len(columns_index)))
#     columns_index =[]
#     for column_name in gbm_data_train.columns[1:]:
#         columns_index.append(column_name)
    #数据只保留从T检验筛选出的特征数据，重新组合成data
    if  not 'label' in columns_index:
        columns_index = ['label'] + columns_index
    gbm_train = gbm_data_train[columns_index]  
    lgg_train = lgg_data_train[columns_index]  

    data = pd.concat([gbm_train, lgg_train])
    data = data.sample(frac=1.0,random_state=random_state)  # 全部打乱

    #缪斯选择器筛选特征
    #主要思想是在一个特征下，不同 类别的分布是有明显差异的，如果各个类别都是均匀分布，那这个特征就没有用。
    max_columns_num = 200  #这个值是人工定义值
    muse = MUSESelector (num_features=max_columns_num)
    columns_index = muse.select(data, 'label')

    print("缪斯选择器筛选后剩下的特征数：{}个".format(len(columns_index)))
    

    #数据只保留从T检验筛选出的特征数据，重新组合成data
#     columns_index =[]
#     for column_name in gbm_data_train.columns[1:]:
#         columns_index.append(column_name)
    if  not 'label' in columns_index:
        columns_index = ['label'] + columns_index
    gbm_train = gbm_data_train[columns_index]  
    lgg_train = lgg_data_train[columns_index]  

    data = pd.concat([gbm_train, lgg_train])
    data = data.sample(frac=1.0,random_state=random_state)  # 全部打乱

    #再把特征值数据和标签数据分开
    x = data[data.columns[1:]]
    y = data['label']
    #先保存X的列名
    columnNames = x.columns

    lassoCV_x = x.astype(np.float32)#把x数据转换成np.float格式
    lassoCV_y = y

    standardscaler = StandardScaler()
    lassoCV_x = standardscaler.fit_transform(lassoCV_x)#对x进行均值-标准差归一化
    lassoCV_x = pd.DataFrame(lassoCV_x,columns=columnNames)#转 DataFrame 格式

    # 形成5为底的指数函数
    # 5**（-3） ~  5**（-2）
    alpha_range = np.logspace(-3,-2,50,base=5)
    #alpha_range在这个参数范围里挑出aplpha进行训练，cv是把数据集分5分，进行交叉验证，max_iter是训练1000轮
    lassoCV_model = LassoCV(alphas=alpha_range)
    #进行训练
    lassoCV_model.fit(lassoCV_x,lassoCV_y)

    #打印训练找出来的入值
    print(lassoCV_model.alpha_)
    # print("Coefficient of the model:{}".format(lassoCV_model.coef_) )
    # print("intercept of the model:{}".format(lassoCV_model.intercept_))

    coef = pd.Series(lassoCV_model.coef_, index=columnNames)
    print("从原来{}个特征，筛选剩下{}个".format(len(columnNames),sum(coef !=0)))
    print("分别是以下特征")
    print(coef[coef !=0])
    index = coef[coef !=0].index
    lassoCV_x = lassoCV_x[index]
    # lassoCV_x.head()
    index_ = coef[coef !=0].index
    rforest_x = x[index_]
    rforest_y = y
    standardscaler = StandardScaler()
    rforest_x = standardscaler.fit_transform(rforest_x)#对x进行均值-标准差归一化
    x_train,x_test, y_train, y_test = train_test_split(rforest_x,rforest_y,test_size=0.2,random_state=42,stratify=rforest_y)
    model_forest = RandomForestClassifier(n_estimators=30,random_state=random_state).fit(x_train,y_train)
    score = model_forest.score(x_test, y_test)
    print("在验证集上的准确率：{}".format(score))
    #把随机森林的模型保存下来
    joblib.dump(index, "index"+model_path)
    joblib.dump(model_forest, "model_forest"+model_path)
    joblib.dump(standardscaler, "standardscaler"+model_path)
    
    gbm_test = pd.read_csv(test_file[0])
    lgg_test = pd.read_csv(test_file[1])
    #再把特征值数据和标签数据分开
    data_test = pd.concat([gbm_test,lgg_test],axis=0)

    x_test_data = data_test[data_test.columns[1:]]
    #只提取之前Lasso 筛选后的
    index = coef[coef !=0].index
    x_test_data = x_test_data[index]

    columnNames = x_test_data.columns
    x_test_data = x_test_data.astype(np.float32)
    
    standardscaler=joblib.load("standardscaler"+model_path)
    x_test_data = standardscaler.transform(x_test_data) #均值-标准差归一化
    x_test_data = pd.DataFrame(x_test_data,columns=columnNames)
    y_test_data = data_test['label']

    print("测试集一共有{}行特征数据，{}列不同特征,包含HGG:{}例，LGG:{}例".format(len(x_test_data),x_test_data.shape[1],len(gbm_test),len(lgg_test)))
    #加载保存后的模型，然后进行预测
    model_forest = joblib.load("model_forest"+model_path) #这是自己训练模型，记得替换自己的。
    score = model_forest.score(x_test_data, y_test_data)
    print("在测试集上的准确率：{}".format(score))
    
    
    #绘制混淆矩阵图方法1
    

    predict_label = model_forest.predict(x_test_data) #预测的标签
    label = y_test_data.to_list()  #真实标签
    confusion = confusion_matrix(label, predict_label)#计算混淆矩阵

    return confusion