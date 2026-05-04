from Load import *
import numpy as np
from tkinter import messagebox
import json
def delete():
    words=load()
    sentences = [item["text"] for item in words]
    labels = np.array([item["label"] for item in words])
    if len(sentences)>20 and len(labels)>20:
        sentences.pop()
        labels=np.delete(labels,len(labels)-1)
        data = []
        for sentence, label in zip(sentences, labels):
            data.append({
                "text": sentence,
                "label": int(label)})
        with open('training_data.json', 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        words = set()
        x = [item["EPOCS"] for item in words]
        y = [item["LEN"]for item in words]
        z = [item["LOSS"]for item in words]
        c = [item["ACCURACY"]for item in words]
        data = []
        data.append({
            "EPOCS": int(x[0]),
            "LEN": int(y[0])-1,
            "LOSS": float(z[0]),
            "ACCURACY": float(c[0])})

        with open('setting.json', 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    else:
        messagebox.showwarning("Системное сообщение",
                               "Датасет в исходном состоянии.Выполнить стирание не возможно.")