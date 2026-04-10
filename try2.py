import numpy as np 
import pandas as pd
import sys
import time
import os
import re
import time
from datetime import datetime
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import camelot.io as camelot




''''''''''''''''''''''''''''''''''''''''''''''''''''''

#extracting data
def read_image(image):
 
    pytesseract.pytesseract.tesseract_cmd =r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    fulltext = pytesseract.image_to_string(image, lang='eng')

    print("fulltext : ", fulltext)

    return fulltext


# Takes a pdf path and return list of images path
def pdf_to_images(pdf_path):
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    images = convert_from_path(pdf_path, 500, poppler_path=r'C:\poppler-0.68.0\bin')
    return (np.array(images[0]))


# Takes OCR text from first page and detects IFSC code, to infer the bank by using it
def classify_bank(text):
    banks = {"YES": "YES BANK","SBI":"SBI BANK","HDFC":"HDFC BANKS"}
    ifsc = get_ifsc(text)
    bank = ""
    for j in banks.keys():
        if j in ifsc:
            bank = banks[j]
            break
    return (ifsc, bank)


#IFSC
def get_ifsc(text):
    
    def replace(text):
        return text.replace('?', '7')
    ifsc = text.find("IFSC")
    new_text = text[ifsc : ifsc + 30]
    new_text = replace(new_text)
    #code = re.findall(r'[A-Z0-9]{4}', new_text)[0]
    return new_text


#Account Number
def get_acc(text):
    if '-' in list(text):
        text = text.replace('-', '')
    
    index = text.lower().find('account n')
    try:
        text = re.findall(r'[0-9]{9,18}', text[index:])[0]
    except:
        return 0
    return text


#Account Holder Name
def get_name(info):

    title = ["mr.", "shri", "ms.", "mrs."]
    for i in info:
        for j in title:
            if j in i.lower():
                return (i.lower().replace(j, "").upper())
    return (-1)



#This funtion returns the difference in months between 2 dates passed
def month_diff(d1, d2):
    return abs(d1.month - d2.month + 12 * (d1.year - d2.year))


def all_bank(pdf_path):
    d = camelot.read_pdf(pdf_path, pages="all")

    df = pd.DataFrame(columns=d[0].df.columns)

    for i in range(len(d)):
        df = pd.concat([df, d[i].df], axis=0)
    df.shape
    df.columns = df.iloc[0, :]
    df = df.drop([0], axis=0)
    df = df.reset_index()
    df = df.drop(["index"], axis=1)
    df.columns = ['Transaction Date', 'Description','cheque', 'Value Date', 'Debit', 'Credit', 'Balance']

    for i in df.index:
        try:
            l = df["Value Date"][i].split()
            df["Transaction Date"][i] = l[0]
            df["Value Date"][i] = l[1]
            p = " ".join(l[2:]) + df["Description"][i]
            df["Description"][i] = p
            df['cheque']=""
        except:
            continue
    df = df.drop(len(df) - 1)
    df["Balance"] = [float(str(i).replace(",", "")) for i in df["Balance"]]
   

    # print(df.head())
    df.to_excel(pdf_path[:pdf_path.find(".")] + ".xlsx", index=False)





def extract_data(pdf_path):
    print("main function")
    #Calling funtion for image of the 1st page
    im = pdf_to_images(pdf_path)
    h, w, _ = im.shape
    #Cropping for the relevant area
    crop = im[1:h // 3, :, :]
    #OCR
    info = read_image(crop)
    #Indentify bank
    ifsc, bank = classify_bank(info)
    # Get account name
    name = get_name(info.split("\n"))
    # Get account number
    acc_no = get_acc(info)

    #print("[INFO] Information:")
    #print(acc_no)
    #print("IFSC = ", ifsc)
    #print("Bank = ", bank)
    #print("Name = ", name)

    print("[INFO] Exracting transactions...")
    #if bank == "YES BANK":
    #    (pdf_path)
    #if bank == "ALLAHABAD BANK":
    all_bank(pdf_path)
    #else:
     #   print("Not available")
    #print("[INFO] Exported Transactions...")
    return(name, acc_no, bank, ifsc)


def classify_trans(df):
    # df = pd.read_excel("all_bank.xlsx")
    df['Description'] = df['Description'].astype('string')
    t = df["Description"]
    t = t.str.lower()

    #print(t)
    # Removing numbers and special characters
    
    text = t.str.replace('\d+', '')
    text = t.str.replace("/", "")
    text = t.str.replace("\\", "")
    text = t.str.replace(":", "")
    text = t.str.replace("\n", " ")
    text = t.str.replace("-", " ")
    text = t.str.replace("/", " ") 

    text = str(text)

    # Removing extra spaces created due to the above step
    """""
    for i in range(len(text)):
        x = text[i].str.split()
        for j in range(len(x)):
            x[j] = x[j].str.strip()
        text[i] = " ".join(x)
    """
    #Rewriting the dictionary in a better implementation
    labels = {"imps": "imps", "rrn": "imps", "loan": "loan", "emi": "emi", "amazon": "shopping", "flipkart": "shopping",
              "mutualfund": "invest", "txn paytm": "trf", "restaurant": "food", "paytm": "trf",
              "atd": "atm", "atm": "atm", "net txn": "nettxn", "cash": "cash", "funds trf": "trf", "neft": "neft",
              "interest": "interest",
              "metro": "travel", "swiggy": "food", "faasos": "food", "zomato": "food", "upi": "trf", "ola": "travel",
              "refund": "refund",
              "charge": "bank_charges", "pca": "trf"}

    labs = []
    # Labelling the transaction according to the dictionary defined
    for i in text:
        f = 0
        for j in list(labels.keys()):
            if j in i:
                labs.append(labels[j])
                f = 1
                break
        if f == 0:
            labs.append("miscellaneous")
    df["Label"] = pd.DataFrame(labs)

    x = df.Description.apply(lambda x: re.findall(r'[\w\.-]+@[\w\.-]+', str(x)))
    df["Remark"] = pd.DataFrame(x)

    return (df)

def money(df):
    money = []
    type = []

    for i in df.index:
     if pd.isna(df["Debit"][i]) or df["Debit"][i] == '':
        df.at[i, "Debit"] = 0
     if pd.isna(df["Credit"][i]) or df["Credit"][i] == '':
        df.at[i, "Credit"] = 0

    df["Debit"] = [float(str(i).replace(",", "")) for i in df["Debit"]]
    df["Credit"] = [float(str(i).replace(",", "")) for i in df["Credit"]]

    for i in df.index:
       
        if df["Debit"][i] > 0:
             money.append(-df["Debit"][i])
             type.append("Debit")
        else:
            money.append(df["Credit"][i])
            type.append("Credit")

    return (pd.concat([df, pd.DataFrame(money, columns=["flow"]), pd.DataFrame(type, columns=["type"])], axis=1))

def cash_inflow(df):
    print("[INFO] For cash Inflow...")
    df = df[df.type == "Credit"]
    # analyse(df)

    labels = df["Label"].unique()
    label_sums = {label: 0 for label in labels}
    label_sums = {}
    for label in labels:
        label_sum = df[df["Label"] == label]["flow"].abs().sum()
        label_sums[label] = label_sum
        
    return(label_sums)


def cash_outflow(df):
    print("[INFO] For cash outflow")
    df = df[df.type == "Debit"]

    labels = df["Label"].unique()
    label_sums = {}
    for label in labels:
        label_sum = df[df["Label"] == label]["flow"].abs().sum()
        label_sums[label] = label_sum
        
    return(label_sums)


def calc_weight(inflow, out):

    all_keys = ['imps', 'interest', 'trf', 'neft', 'miscellaneous']
    dict1 = {key: 0 for key in all_keys}

    all_keys = ['trf', 'food', 'atm', 'neft', 'travel','miscellaneous']
    dict2 = {key: 0 for key in all_keys}

    dict1.update(inflow)
    dict2.update(out)

    print(dict1)
    print(dict2)

    
    inScore=  (dict1['imps'] * 2) +  (dict1['interest'] * 1) + (dict1['trf'] * 1) + (dict1['neft'] * 1) + (dict1['miscellaneous']*1)
    outScore = (dict2['trf'] * 2) + (dict2['food'] * 1) + (dict2['atm'] * 2) + (dict2['travel'] * 2) + (dict2['miscellaneous']*1)
    
    overallScore = inScore - outScore
    scaled_score = ((overallScore - (-50000)) / (50000 - (-50000)) * (10 - 0) + 0)

    
    print("INSCORE",inScore)
    print("OUTSCORE",outScore)
    print("OVERALL", overallScore)
    print("SCALED", scaled_score)



def main():

    pdf_path="yesTable1.pdf"
    #print("[INFO] Starting extraction...")
    name, acc_no, bank, ifsc = extract_data(pdf_path)
    data = pd.read_excel(pdf_path[:pdf_path.find(".")] + ".xlsx")
    
    info = {"name": name, "bank": bank, "account_no": acc_no, "ifsc": ifsc}
    print("INFO", info)
    print("DATA", data)

    print("[INFO] Classifying Transactions...")
    data = classify_trans(data)
    data = money(data)

    print(data)
    print("[INFO] Analysing Cash Inflow and Outflow")
    inflow = cash_inflow(data)
    out = cash_outflow(data)

    print("inflow ", inflow)
    print("outflow", out)
    calc_weight(inflow, out)

    

  


main()