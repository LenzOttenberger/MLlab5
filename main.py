import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

#генерация данных
np.random.seed(42)

X = np.random.randint(0, 2, size=(100, 12))

# [1, 0] — правящая партия
# [0, 1] — оппозиция

Y = np.zeros((100, 2))

for i in range(100):
    if np.sum(X[i]) > 6:
        Y[i] = [1, 0]
    else:
        Y[i] = [0, 1]

np.savetxt("dataIn.txt", X, fmt='%d')
np.savetxt("dataOut.txt", Y, fmt='%d')

#подготовка данных
y_labels = np.argmax(Y, axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_labels,
    test_size=0.3,
    random_state=42
)

#нормализация
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#создание нейросети
model = keras.Sequential([

    #скрытый слой
    keras.layers.Dense(
        16,
        activation='sigmoid',  # logsig
        input_shape=(12,)
    ),

    #выходной слой
    keras.layers.Dense(
        2,
        activation='softmax'
    )
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

#компиляция модели
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=8,
    validation_data=(X_test, y_test),
    verbose=1
)

#предсказание
y_pred_probs = model.predict(X_test)

y_pred = np.argmax(y_pred_probs, axis=1)

#метрики качества
accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("Метрики качества модели")
print("==============================")

print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

#матрица ошибок
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        'Правящая партия',
        'Оппозиция'
    ]
)

disp.plot(cmap='Blues')

plt.title("Матрица ошибок")

plt.show()

#график функции потерь
plt.figure(figsize=(10, 5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.xlabel('Эпоха')
plt.ylabel('Loss')

plt.title('Изменение функции потерь')

plt.legend()
plt.grid()

plt.show()

#график точности
plt.figure(figsize=(10, 5))

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.xlabel('Эпоха')
plt.ylabel('Accuracy')

plt.title('Изменение точности модели')

plt.legend()
plt.grid()

plt.show()

#предсказания предсказаний
plt.figure(figsize=(12, 5))

plt.plot(
    y_test,
    'o-',
    label='Истинные значения'
)

plt.plot(
    y_pred,
    'x--',
    label='Предсказания модели'
)

plt.xlabel('Номер примера')
plt.ylabel('Класс')

plt.title('Сравнение предсказаний модели')

plt.legend()
plt.grid()

plt.show()