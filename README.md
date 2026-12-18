# Malaria e iris con Python: aprendizaje automático y redes convolucionales

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github.com/CarenMoreno/malaria-cnn-iris-m/blob/main/notebooks/Actividad3_Grupal_IA_con_Python.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-yellow)
![Licencia](https://img.shields.io/badge/licencia-MIT-green)

<div align="center">

# Malaria e iris con Python: aprendizaje automático y redes convolucionales

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://google.com)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-yellow)
![Licencia](https://img.shields.io/badge/licencia-MIT-green)

</div>


Dos problemas de clasificación resueltos en un mismo cuaderno de Google Colab:

1. **Flores de iris** con tres algoritmos clásicos (SVM, Random Forest y Naive Bayes) y una comparación honesta de cuál conviene.
2. **Malaria en imágenes de microscopio**: una red neuronal convolucional (CNN) que distingue células sanguíneas infectadas por el parásito de células sanas, con un 95,4 % de *accuracy* en test.

El trabajo nació como actividad grupal del máster en Bioinformática de la UNIR (asignatura Programación en Python) y lo dejo aquí ordenado y documentado para poder reutilizarlo.

![Células parasitadas y sanas](imagenes/malaria_ejemplos_clases.png)

## Contenido

- [Qué se hizo](#qué-se-hizo)
- [Resultados](#resultados)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Cómo ejecutarlo](#cómo-ejecutarlo)
- [Datos](#datos)
- [Decisiones de diseño](#decisiones-de-diseño)
- [Limitaciones y mejoras posibles](#limitaciones-y-mejoras-posibles)
- [Autoras](#autoras)
- [Referencias](#referencias)

## Qué se hizo

### Parte 1: cuaderno colaborativo en Colab
El cuaderno se creó en Google Colab y se compartió con todas las integrantes del grupo con rol de editora. Las instrucciones paso a paso están en la primera sección del propio cuaderno.

### Parte 2: iris con scikit-learn
- Codificación *one hot* de la especie.
- División 70 % entrenamiento y 30 % test, estratificada.
- Entrenamiento de SVM (con `StandardScaler`), Random Forest y Naive Bayes gaussiano.
- Métricas por clase (precisión, recall y f1-score), matrices de confusión y validación cruzada de 5 particiones para no depender de un test de solo 45 flores.

### Parte 3: malaria con Keras
- Carga y preprocesamiento con OpenCV: lectura, paso de BGR a RGB, redimensión a 100 x 100 y normalización a [0, 1].
- División 70 % entrenamiento, 15 % validación y 15 % test, estratificada.
- CNN con tres bloques de convolución y pooling (filtros de 5x5, 3x3 y 3x3), Dropout, capa densa y salida sigmoid.
- Entrenamiento con `EarlyStopping`, curvas de pérdida y accuracy, evaluación en test, matriz de confusión y análisis de errores con imágenes.

## Resultados

### Iris (test de 45 flores y validación cruzada)

| Modelo | Accuracy | F1 macro | Errores en test | F1 macro (validación cruzada) |
|---|---|---|---|---|
| *SVM* | 0,933 | 0,933 | 3 | 0,960 ± 0,039 |
| *Naive Bayes* | 0,911 | 0,911 | 4 | 0,947 ± 0,040 |
| *Random Forest* | 0,889 | 0,888 | 5 | 0,946 ± 0,027 |

No hay un ganador contundente. El SVM queda primero en las dos evaluaciones, pero por poco. Setosa se separa sin errores con los tres modelos y todos los fallos ocurren entre versicolor y virginica.

![Matrices de confusión en iris](imagenes/iris_matrices_confusion.png)

### Malaria (4.134 imágenes de test)

| Clase | Precisión | Recall | F1-score |
|---|---|---|---|
| Parasitized | 0,964 | 0,943 | 0,954 |
| Uninfected | 0,945 | 0,965 | 0,955 |

Accuracy en test: **95,4 %** (pérdida 0,141). De 2.067 células parasitadas, la red detectó 1.950 y se le escaparon 117. De 2.067 células sanas, marcó como infectadas 73.

![Curvas de entrenamiento](imagenes/cnn_curvas_entrenamiento.png)

La pérdida de validación deja de bajar hacia la época 7, mientras la de entrenamiento sigue cayendo. Por eso `EarlyStopping` recupera los pesos de esa época.

![Matriz de confusión de la CNN](imagenes/cnn_matriz_confusion.png)

Hay más falsos negativos que falsos positivos, y en un cribado de malaria es el error más caro: un falso positivo se corrige con una segunda revisión, pero un falso negativo deja a una persona sin diagnóstico.

<details>
<summary>Ejemplos de predicciones correctas e incorrectas</summary>

![Predicciones correctas](imagenes/cnn_ejemplos_correctos.png)

![Predicciones incorrectas](imagenes/cnn_ejemplos_errores.png)

</details>

## Estructura del repositorio

```
malaria-cnn-iris-ml/
├── notebooks/
│   └── Actividad3_Grupal_IA_con_Python. Moreno_Pastrana.ipynb    # cuaderno completo con salidas
├── imagenes/                                                     # figuras usadas en este README
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

Las imágenes del dataset no se incluyen (son más de 27.000 archivos). Mira la sección de datos para descargarlas.

## Cómo ejecutarlo

### Opción A: en Google Colab (la más sencilla)

1. Pulsa el botón "Abrir en Colab" del principio.
2. Descarga el dataset (ver más abajo), comprime las carpetas `Parasitized` y `Uninfected` en `Parasitized.zip` y `Uninfected.zip`, y súbelos a una carpeta de tu Drive llamada `Malaria`.
3. Activa la GPU: Entorno de ejecución > Cambiar tipo de entorno de ejecución > T4 GPU.
4. Ejecuta todo: Entorno de ejecución > Ejecutar todo. La primera vez te pedirá permiso para montar Drive.

### Opción B: en tu ordenador

```bash
git clone https://github.com/TU_USUARIO/malaria-cnn-iris-ml.git
cd malaria-cnn-iris-ml
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/Actividad3_Grupal_IA_con_Python.ipynb
```

Fuera de Colab, el cuaderno busca las imágenes en la carpeta que indique la variable de entorno `MALARIA_DIR` (debe contener las subcarpetas `Parasitized` y `Uninfected`). Si no la defines, usa una carpeta `Malaria` junto al cuaderno. En Windows PowerShell:

```powershell
$env:MALARIA_DIR = "C:\ruta\a\Malaria"
```

Sin GPU, cada época tarda alrededor de un minuto con este tamaño de imagen.

## Datos

- **Iris**: se carga directamente con `sns.load_dataset('iris')`. 150 flores, 4 medidas y 3 especies.
- **Malaria**: *Cell Images for Detecting Malaria*, del Lister Hill National Center for Biomedical Communications (Biblioteca Nacional de Medicina de EE. UU.). Son 27.558 imágenes de células segmentadas de frotis de sangre fino, 13.779 parasitadas y 13.779 sanas. Se puede descargar desde la [página del NLM](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html) o desde [Kaggle](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria). Revisa las condiciones de uso en la fuente antes de redistribuirlo.

Las imágenes originales miden entre unos 76 y 259 píxeles de lado y tienen 3 canales de color.

## Decisiones de diseño

- **One hot en lugar de 0, 1 y 2** para las especies de iris, porque los números sugerirían un orden que no existe.
- **Test del 30 % en iris.** Con solo 150 flores, un test de 20 % hace que cada error pese más de 3 puntos de accuracy.
- **Validación cruzada** para no sacar conclusiones de 45 muestras.
- **100 x 100 píxeles en malaria**, un punto medio entre conservar detalle y mantener el entrenamiento rápido. Con `cv2.INTER_AREA`, que es la interpolación recomendada al reducir.
- **Tres canales (RGB)**, porque el parásito se reconoce sobre todo por su tinción morada.
- **Salida sigmoid y `binary_crossentropy`**, porque son dos clases y una sola neurona de salida basta.
- **Normalización por lotes** con `tf.data`, para no guardar todo el conjunto como decimales (más de 3 GB) y que quepa en la memoria de Colab.
- **`EarlyStopping`** con paciencia de 3 épocas sobre la pérdida de validación.

## Limitaciones y mejoras posibles

- Al reducir a 100 x 100, los parásitos muy pequeños pueden quedar en un par de píxeles y la red los pasa por alto. Probar 128 x 128 podría ayudar.
- No se usó aumento de datos (giros, cambios de brillo).
- Se podría probar *transfer learning* con una red preentrenada como MobileNet o ResNet.
- El umbral de decisión es 0,5. Para priorizar la sensibilidad se podría bajar, aceptando más falsos positivos.
- Es un ejercicio académico. No es una herramienta de diagnóstico y no debe usarse como tal.

## Autoras

- Caren Moreno
- Analía Pastrana

Máster en Bioinformática, Universidad Internacional de La Rioja (UNIR).

## Referencias

- Rajaraman, S., Antani, S. K., Poostchi, M., et al. (2018). Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection in thin blood smear images. *PeerJ*, 6, e4568.
- Documentación de [scikit-learn](https://scikit-learn.org), [Keras](https://keras.io) y [OpenCV](https://opencv.org).
- Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2), 179-188.

## Licencia

Código bajo licencia MIT (ver `LICENSE`). Los datos de malaria tienen sus propias condiciones, indicadas por la fuente.
