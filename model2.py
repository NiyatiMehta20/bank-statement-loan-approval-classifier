import matplotlib as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from keras.layers import Dense, Activation, Dropout
from keras.optimizers import Adam
from keras.metrics import Accuracy
from matplotlib import pyplot as plt

bank_df = pd.read_csv("UniversalBank.csv")
print(bank_df.head())
print(bank_df.shape)
print(bank_df.info())
print(bank_df.describe())
print(bank_df.describe().transpose())
print(bank_df.isnull().sum())

print("Average age in the data ", bank_df["Age"].mean())
print("percentage of users owning a credit card ", sum(bank_df["CreditCard"]==1)/len(bank_df)*100)
print("percentage of users with a good financial hold ", sum(bank_df["bankS"]==1)/len(bank_df)*100)
print("percentage of users approved of loan ",sum(bank_df["Personal Loan"]==1)/len(bank_df)*100)

''''
sns.countplot(x=bank_df["Personal Loan"])
plt.show()

sns.countplot(x=bank_df["Education"])
plt.show()

sns.countplot(x=bank_df["CreditCard"])
plt.show()

sns.countplot(x=bank_df["bankS"])
plt.show()


sns.countplot(x=bank_df["Cibil Score"])
plt.show()

plt.figure(figsize=(20,10))
sns.countplot(x=bank_df["Age"])
plt.savefig('Age.png', facecolor='w', bbox_inches='tight')
plt.show()
'''
plt.figure(figsize=(15,8))
sns.distplot(bank_df["Income"])
plt.show()


personal_loans = bank_df[bank_df['Personal Loan'] == 1].copy()
no_personal_loans = bank_df[bank_df['Personal Loan'] == 0].copy()

print()
print()
print("Dataframe with approved personal loans")
print(personal_loans.describe().T)
print()
print()

print("Dataframe with unapproved personal loans")
print(no_personal_loans.describe().T)

'''''
plt.figure(figsize=(15,8))
sns.distplot(personal_loans["Income"], label='Approved')
sns.distplot(no_personal_loans["Income"], label='Not Approved')
plt.legend()
plt.savefig('Approved_Not_Approved.png', facecolor='w', bbox_inches='tight')
plt.show()

plt.figure(figsize=(15,8))
sns.distplot(personal_loans["bankS"], label='Approved')
sns.distplot(no_personal_loans["bankS"], label='Not Approved')
plt.legend()
plt.savefig('Approved_Not_Approved.png', facecolor='w', bbox_inches='tight')
plt.show()

plt.figure(figsize=(15,8))
sns.distplot(personal_loans["Cibil Score"], label='Approved')
sns.distplot(no_personal_loans["Cibil Score"], label='Not Approved')
plt.legend()
plt.savefig('Approved_Not_Approved.png', facecolor='w', bbox_inches='tight')
plt.show()

cm = bank_df.corr()
plt.figure(figsize=(20,20))
sns.heatmap(cm, annot=True)
plt.savefig('Heatmap.png', facecolor='w', bbox_inches='tight')
plt.show()

plt.figure(figsize=(15,8))
sns.distplot(bank_df["CCAvg"])
plt.savefig('Average CC Spending.png', facecolor='w', bbox_inches='tight')
plt.show()

plt.figure(figsize=(15,8))
sns.distplot(personal_loans["CCAvg"])
sns.distplot(no_personal_loans["CCAvg"])
plt.savefig('Personal loans.png', facecolor='w', bbox_inches='tight')
plt.show()
'''

from keras.utils import to_categorical

X = bank_df.drop(columns=["Personal Loan"])
y = bank_df["Personal Loan"]
y = to_categorical(y)



print("\n Dividing data in test and train")
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


print("X train ",X_train.shape)
print("X test ", X_test.shape)
print("Y train ", y_train.shape) 
print("Y test ",y_test.shape)


print("\n Building neural network model")
# sequential model
ann_model = keras.Sequential()

# adding dense layer
ann_model.add(Dense(250, input_dim=15, kernel_initializer='normal', activation='relu'))
ann_model.add(Dropout(0.3))
ann_model.add(Dense(500, activation='relu'))
ann_model.add(Dropout(0.3))
ann_model.add(Dense(500, activation='relu'))
ann_model.add(Dropout(0.3))
ann_model.add(Dense(500, activation='relu'))
ann_model.add(Dropout(0.4))
ann_model.add(Dense(250,activation='linear'))
ann_model.add(Dropout(0.4))

# adding dense layer with softmax activation/output layer
ann_model.add(Dense(2, activation='softmax'))
print(ann_model.summary())


print("trainig the model")
from keras import backend as K

def recall_m(y_true, y_pred):
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    recall = true_positives / (possible_positives + K.epsilon())
    return recall

def precision_m(y_true, y_pred):
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    precision = true_positives / (predicted_positives + K.epsilon())
    return precision

def f1_m(y_true, y_pred):
    precision = precision_m(y_true, y_pred)
    recall = recall_m(y_true, y_pred)
    return 2*((precision*recall)/(precision+recall+K.epsilon()))

ann_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=[f1_m]) # metrics=['accuracy']
history = ann_model.fit(X_train, y_train, epochs=20, validation_split=0.2, verbose=1)


plt.figure(figsize=(15,8))
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model Loss')
plt.ylabel('loss')
plt.legend(['train_loss','val_loss'], loc = 'upper right')
plt.savefig('modelloss.png', facecolor='w', bbox_inches='tight')
plt.show()


print("evaluating the model preformance")
predictions = ann_model.predict(X_test)
predict = []

for i in predictions:
    predict.append(np.argmax(i))


from sklearn import metrics
y_test = np.argmax(y_test, axis=1)

f1_test = metrics.f1_score(y_test, predict)
prec = metrics.precision_score(y_test, predict)
rec = metrics.recall_score(y_test, predict)
acc = metrics.accuracy_score(y_test, predict)

print ("F1 Score: {:.4f}.".format(f1_test))
print ("Precision: {:.4f}.".format(prec))
print ("Recall: {:.4f}.".format(rec))
print ("Accuracy: {:.4f}.".format(acc)) 

conf_mat = metrics.confusion_matrix(y_test, predict)
plt.figure(figsize=(10,8))
sns.heatmap(conf_mat, annot=True, cbar=False)
plt.savefig('conf_matrix.png', facecolor='w', bbox_inches='tight')
plt.show()

print(metrics.classification_report(y_test, predict))
