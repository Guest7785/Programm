
import numpy as np
import json
def dataset():
    sentences = [
        'Ты лучший, спасибо за видео','Статья супер, подписка!','Огонь! Ты молодец','Отличный контент, лайк',
        'Очень полезная статья, жду ещё','Автор молодец, всё понятно','Спасибо огромное, ты молодец','Статья супер, лайк',
        'Огромное спасибо, класс','Ты просто супер','Ты дурак, и видео твоё глупое','Ужасный контент, отписка',
        'Автор идиот, ничего не знает','Глупость какая-то, дизлайк','Ты полный идиот','Глупый автор, отписываюсь',
        'Какой же ты идиот','Ужас, просто кошмар','Дизлайк, отписка!','Ты полный нуб и контент твой ерунда']
    labels = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    data = []
    for sentence, label in zip(sentences, labels):
        data.append({
            "text": sentence,
            "label": int(label)})
    with open('training_data.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
def reboot_dataset(x,y,z,c):
    data = []
    data.append({
        "EPOCS": int(x),
        "LEN": len(y),
        "LOSS": float(z),
        "ACCURACY": float(c)})
    with open('setting.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
