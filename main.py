
from Learn import *
import tkinter as tk
from Words import *
from Delete import *
from Training import *
from Add import *
def on_text_change(*args):
    text_length = len(text_var.get())
    button3.config(state='normal' if text_length > 10 else 'disabled')
    button4.config(state='normal' if text_length > 10 else 'disabled')
def text():
    x = set()
    k_epoch = [item["EPOCS"] for item in x]
    k_accuracy = [item["ACCURACY"] for item in x]
    k_loss = [item["LOSS"] for item in x]
    k_sentences = [item["LEN"] for item in x]
    label2.config(text=f"Фраз в датасете: {k_sentences}", font=("Arial", 12, "bold"))
    label3.config( text=f"Эпох обучения: {k_epoch}", font=("Arial", 12, "bold"))
    label4.config( text=f"Точность: {float(k_accuracy[0]):.4f}", font=("Arial", 12, "bold"))
    label5.config(text=f"LOSS: {float(k_loss[0]):.4f}", font=("Arial", 12, "bold"))
def button1_click():
    num = entry1.get()
    if num.isdigit() and int(num) > 0:
        result = messagebox.askokcancel("Подтверждение", "Вы уверены, что хотите продолжить?")
        if result:
            learn(int(num))
            messagebox.showwarning("Системное сообщение","Обучение нейросети завершено ")
            text()
    else:
        messagebox.showwarning("Предупреждение", "Во втором поле должно быть число!")
def button2_click():
    result = messagebox.askokcancel("Подтверждение", "Вы уверены, что хотите продолжить?")
    if result:
        dataset()
        learn(10)
        messagebox.showwarning("Системное сообщение","Датасет сброшен до исходного состояния 20 фраз. Нейросеть обучена на стандартном датасете")
        text()
def button3_click():
    result = messagebox.askyesno('Подтверждение','Это был положительный комментарий?')
    txt = entry2.get()
    if result:
        n = 0
        add(n,txt)
    else:
        n = 1
        add(n,txt)
    text()
    entry2.delete(0, 'end')
    label7.config(text=f"", font=("Arial", 12, "bold"))
def button4_click():
    txt=entry2.get()
    t=training(txt)
    if t > 0.5:
        label7.config(text=f"ТОКСИЧНО! (Уверенность: {t:.4f})", font=("Arial", 12, "bold"))
    else:
        label7.config(text=f"ДОБРО! (Уверенность: {t:.4f}", font=("Arial", 12, "bold"))
def button5_click():
    delete()
    text()
root = tk.Tk()
root.title("Проверка токсичности комментариев")
root.geometry("1000x450")
text_var = tk.StringVar()
text_var.trace_add('write', on_text_change)
title_label = tk.Label(root, text="Обучение", font=("Arial", 12, "italic","bold"))
title_label.pack()
# Фрейм 1 — для полей ввода (расположен сверху)
frame1 = tk.Frame(root, bg="lightgray", relief="groove", borderwidth=2)
frame1.pack(fill="x", padx=10, pady=5)
label1 = tk.Label(frame1, text="Количество эпох обучения",font=("Arial", 12, "bold"), bg="white", relief="solid", borderwidth=1)
label1.grid(row=0, column=0, pady=5, padx=5, sticky="nsew")
entry1 = tk.Entry(frame1, width=35)
entry1.grid(row=1, column=0, pady=5, padx=5, sticky="nsew")
entry1.insert(0, '10')
button1 = tk.Button(frame1, text="Обучить на текущем датасете",font=("Arial", 12), command=button1_click, bg="white")
button1.grid(row=0, column=1,rowspan=2, pady=5, padx=5, sticky="nsew")
button2 = tk.Button(frame1, text="Вернуть датасет в исходное состояние",font=("Arial", 12), command=button2_click, bg="white")
button2.grid(row=0, column=2, pady=5, padx=5, sticky="esnw")
button5 = tk.Button(frame1, text="Стереть последнюю запись в датасете",font=("Arial", 12), command=button5_click, bg="white")
button5.grid(row=1, column=2, pady=5, padx=5, sticky="esnw")
title_label1 = tk.Label(root, text="Текущая конфигурация", font=("Arial", 12,"italic", "bold"))
title_label1.pack()
frame2 = tk.Frame(root, bg="lightblue", relief="ridge", borderwidth=2)
frame2.pack(fill="x", padx=10, pady=5)
label2 = tk.Label(frame2, bg="white", relief="solid", borderwidth=1)
label2.grid(row=0, column=0, pady=5, padx=5, sticky="nsew")
label3 = tk.Label(frame2,  bg="white", relief="solid", borderwidth=1)
label3.grid(row=1, column=0, pady=5, padx=5, sticky="nsew")
label4 = tk.Label(frame2, bg="white", relief="solid", borderwidth=1)
label4.grid(row=0, column=1, pady=5, padx=5, sticky="nsew")
label5 = tk.Label(frame2,  bg="white", relief="solid", borderwidth=1)
label5.grid(row=1, column=1, pady=5, padx=5, sticky="nsew")
title_label2 = tk.Label(root, text="Проверка работы", font=("Arial", 12,"italic", "bold"))
title_label2.pack()
frame3 = tk.Frame(root, bg="lightgreen", relief="sunken", borderwidth=2)
frame3.pack(fill="x",  padx=10, pady=5)
label6 = tk.Label(frame3, text="Введите комментарий для проверки(не более 12 слов)",font=("Arial", 12, "bold"), bg="white", relief="solid", borderwidth=1)
label6.grid(row=0,  pady=5, padx=5, sticky="nsew")
entry2 = tk.Entry(frame3, width=40,  font=("Arial", 12),textvariable=text_var)
entry2.grid(row=1,   pady=5, padx=5, sticky="nsew")
label7 = tk.Label(frame3, text="",font=("Arial", 12, "bold"), bg="white", relief="solid", borderwidth=1)
label7.grid(row=2, pady=5, padx=5, sticky="nsew")
button3 = tk.Button(frame3, text="Сохранить фразу в датасет",font=("Arial", 12), command=button3_click, bg="white",state='disabled')
button3.grid(row=5,rowspan=2, pady=5, padx=5, sticky="nsew")
button4 = tk.Button(frame3, text="Проверить токсичность",font=("Arial", 12), command=button4_click, bg="white",state='disabled')
button4.grid(row=3,rowspan=2, pady=5, padx=5, sticky="nsew")
for i in range(3):  # 3 строки
    frame1.grid_rowconfigure(i, weight=1)
    frame1.grid_columnconfigure(i, weight=1)
for i in range(6):  # 3 строки
    frame3.grid_rowconfigure(i, weight=1)
for i in range(2):  # 3 столбца
    frame2.grid_rowconfigure(i, weight=1)
    frame2.grid_columnconfigure(i, weight=1)
frame3.grid_columnconfigure(0, weight=1)
text()
root.mainloop()