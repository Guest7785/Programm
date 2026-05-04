import torch
import torch.nn as nn
from Load import *
from tkinter import messagebox
import numpy as np
def training(t):
    class TextClassifier(nn.Module):
        def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
            super(TextClassifier, self).__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim)
            self.pooling = nn.AdaptiveAvgPool1d(1)  # аналог GlobalAveragePooling1D
            self.fc1 = nn.Linear(embedding_dim, hidden_dim)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(hidden_dim, output_dim)
            self.sigmoid = nn.Sigmoid()
        def forward(self, x):
            x = self.embedding(x)  # (batch, seq_len) -> (batch, seq_len, emb_dim)
            x = x.transpose(1, 2)  # для pooling: (batch, emb_dim, seq_len)
            x = self.pooling(x).squeeze(2)  # (batch, emb_dim, 1) -> (batch, emb_dim)
            x = self.relu(self.fc1(x))
            x = self.sigmoid(self.fc2(x))
            return x
    def load_model_and_vocabulary():

        with open('word.json', 'r', encoding='utf-8') as f:
            word_index = json.load(f)
        VOCAB_SIZE = 10000
        EMBEDDING_DIM = 40
        HIDDEN_DIM = 24
        MAX_LENGTH = 12
        PADDING_TYPE = 'post'
        model = TextClassifier(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, 1)
        model.load_state_dict(torch.load('text_classifier.pth', map_location='cpu'))
        model.eval()

        return model, word_index, MAX_LENGTH, PADDING_TYPE

    def texts_to_sequences(sentences, word_index):

        sequences = []
        for sentence in sentences:
            seq = []
            for word in sentence.lower().split():
                if word in word_index:
                    seq.append(word_index[word])
                else:
                    seq.append(word_index["<OOV>"])
            sequences.append(seq)
        return sequences

    def pad_sequences(sequences, max_length, padding_type='post'):

        padded = np.zeros((len(sequences), max_length), dtype=int)
        for i, seq in enumerate(sequences):
            if padding_type == 'post':
                padded[i, :min(len(seq), max_length)] = seq[:max_length]
            elif padding_type == 'pre':
                padded[i, -min(len(seq), max_length):] = seq[-max_length:]
        return padded

    def predict_text(text, model, word_index, max_length, padding_type):

        test_sequences = texts_to_sequences([text], word_index)

        test_padded = pad_sequences(test_sequences, max_length, padding_type)

        X_test = torch.tensor(test_padded, dtype=torch.long)

        with torch.no_grad():
            output = model(X_test)
            score = output.squeeze().item()

        return score

    try:
        model, word_index, max_length, padding_type = load_model_and_vocabulary()
    except FileNotFoundError as e:
        messagebox.showwarning("Системное сообщение",
                               f"Ошибка: не найден файл: {e} \n"
                               "Убедитесь, что выполнены:\n"
                               "1. Запущен train_model.py для создания модели и словаря \n"
                               "2. Файлы text_classifier.pth и word_index.json находятся в текущей директории")
        return
    try:
        user_text = t
        t = predict_text(user_text, model, word_index, max_length, padding_type)
        return t
    except Exception as e:
        messagebox.showwarning("Системное сообщение",
                               f"Ошибка при обработке текста: {e} \n"
                               "Убедитесь, что выполнены:\n"
                               "Попробуйте другой текст.\n")

