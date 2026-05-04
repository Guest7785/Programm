import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from collections import Counter
from Words import *
from Load import *
import numpy as np
def learn(num):
    text = load()
    sentences = [item["text"] for item in text]
    labels = np.array([item["label"] for item in text])
    vocab_size = 10000
    oov_tok = "<OOV>"
    max_length = 12
    padding_type = 'post'

    def tokenize_and_build_vocab(sentences, vocab_size, oov_tok):
        words = []
        for sentence in sentences:
            words.extend(sentence.lower().split())
        word_counts = Counter(words)
        most_common = word_counts.most_common(vocab_size - 1)
        vocab = {word: idx + 1 for idx, (word, _) in enumerate(most_common)}  # 1..N
        vocab[oov_tok] = 0  # OOV токен — 0
        return vocab

    word_index = tokenize_and_build_vocab(sentences, vocab_size, oov_tok)
    print("Словарь слов", word_index)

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

    sequences = texts_to_sequences(sentences, word_index)

    def pad_sequences(sequences, max_length, padding_type='post'):
        padded = np.zeros((len(sequences), max_length), dtype=int)
        for i, seq in enumerate(sequences):
            if padding_type == 'post':
                padded[i, :min(len(seq), max_length)] = seq[:max_length]
            elif padding_type == 'pre':
                padded[i, -min(len(seq), max_length):] = seq[-max_length:]
        return padded

    padded = pad_sequences(sequences, max_length, padding_type)
    X = torch.tensor(padded, dtype=torch.long)
    y = torch.tensor(labels, dtype=torch.float32)
    y = y.unsqueeze(1)
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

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

    model = TextClassifier(vocab_size=vocab_size, embedding_dim=40, hidden_dim=24, output_dim=1)
    print(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    epochs = num
    loss1 = 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0

        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            output = model(batch_X)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()

            # Расчёт accuracy для батча
            predicted = (output > 0.5).float()  # бинарная классификация: 0 или 1
            correct = (predicted == batch_y).sum().item()
            correct_predictions += correct
            total_predictions += batch_y.size(0)
            total_loss += loss.item()
        epoch_accuracy = correct_predictions / total_predictions

        if (epoch + 1) % 50 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], '
                  f'Loss: {total_loss / len(dataloader):.4f}, '
                  f'Accuracy: {epoch_accuracy:.4f}')
        loss1 = total_loss / len(dataloader)
    model.eval()
    correct_predictions = 0
    total_predictions = 0

    with torch.no_grad():
        for batch_X, batch_y in dataloader:
            output = model(batch_X)
            predicted = (output > 0.5).float()
            correct = (predicted == batch_y).sum().item()
            correct_predictions += correct
            total_predictions += batch_y.size(0)

    final_accuracy = correct_predictions / total_predictions
    print(f'\nФинальная точность на обучающих данных: {final_accuracy:.4f} '
          f'({correct_predictions}/{total_predictions})')
    reboot_dataset(epochs, sentences,loss1,final_accuracy)
    torch.save(model.state_dict(), 'text_classifier.pth')
    with open('word.json', 'w', encoding='utf-8') as f:
        json.dump(word_index, f, ensure_ascii=False, indent=2)



