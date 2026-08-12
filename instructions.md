Necesito que descargues y organices datasets para practicar los algoritmos del libro "An Introduction to Statistical Learning with Python" (ISLP), uno por capítulo. Estoy en Ubuntu, entorno conda llamado `ml` ya con Python, pandas, scikit-learn, torch y torchvision instalados.

## Setup previo
1. Verifica que `kaggle` CLI esté instalado (`pip install kaggle` si no). Si no hay credenciales configuradas en `~/.kaggle/kaggle.json`, dime y te paso instrucciones para generarlas desde mi cuenta de Kaggle — no las inventes ni asumas que existen.
2. Instala `ucimlrepo` (`pip install ucimlrepo`) para los datasets de UCI.
3. Estoy parado en `~/Github/isl_practice/` (esta es la raíz del proyecto). Crea ahí una carpeta `datasets/` con una subcarpeta por capítulo dentro.

## Estructura de carpetas
```
~/Github/isl_practice/datasets/
  cap03_regresion_lineal/
  cap04_clasificacion/
  cap05_resampling/
  cap06_regularizacion/
  cap07_no_linealidad/
  cap08_arboles/
  cap09_svm/
  cap10_deep_learning/
  cap11_survival_analysis/
  cap12_unsupervised/
  cap13_multiple_testing/
```

## Datasets a descargar por carpeta

**cap03_regresion_lineal/**
- Kaggle: `house-prices-advanced-regression-techniques` (competition, puede requerir aceptar reglas manualmente si el CLI lo bloquea — avísame si pasa)
- Kaggle: `mirichoi0218/insurance` (Medical Cost Personal Datasets)

**cap04_clasificacion/**
- Kaggle: `titanic` (competition)
- UCI vía ucimlrepo: Heart Disease (id=45), Breast Cancer Wisconsin (id=17) — guarda cada uno como CSV en esta carpeta con un script Python que use `fetch_ucirepo`

**cap05_resampling/**
- No descargues nada nuevo — crea un README.md en esta carpeta que diga "Reutiliza datasets de cap03 (Ames Housing) y cap04 (Titanic) con distintos splits/bootstrap"
- Kaggle: `mathchi/diabetes-data-set`

**cap06_regularizacion/**
- Kaggle: `varshamodi/gene-expression-cancer-rna-seq` (si no existe con ese slug, busca el más popular con búsqueda "gene expression cancer RNA-Seq" en Kaggle y usa ese)
- UCI vía ucimlrepo: Communities and Crime (id=183)

**cap07_no_linealidad/**
- UCI vía ucimlrepo: Bike Sharing Dataset (id=275)
- Genera también un script `generar_sintetico.py` en esta carpeta que cree un CSV con `y = sin(x) + ruido_gaussiano` usando numpy, 500 filas, para tener un caso de curva no-lineal controlada

**cap08_arboles/**
- Kaggle: `uciml/adult-census-income`
- UCI vía ucimlrepo: Covertype (id=31) — advertencia: este es grande (~75MB), confirma que se descargó bien

**cap09_svm/**
- UCI vía ucimlrepo: Iris (id=53), Wine (id=109)
- Crea un script `generar_sinteticos.py` que use `sklearn.datasets.make_moons()` y `make_circles()`, guarda cada uno como CSV

**cap10_deep_learning/**
- Crea un script `descargar_cifar10.py` que use `torchvision.datasets.CIFAR10(root='./data', download=True)` — esto baja el dataset directo, no hace falta Kaggle
- Kaggle: `lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`

**cap11_survival_analysis/**
- Kaggle: `blastchar/telco-customer-churn`
- Busca en Kaggle o UCI el dataset "SUPPORT2" (id UCI 880 si existe vía ucimlrepo, si no, dime y busco yo el link)

**cap12_unsupervised/**
- Kaggle: `vjchoudhary7/customer-segmentation-tutorial-in-python` (Mall Customer Segmentation)
- UCI vía ucimlrepo: Human Activity Recognition Using Smartphones (id=240)

**cap13_multiple_testing/**
- README.md que diga "Reutiliza el dataset de gene expression de cap06"
- Crea un script `generar_sintetico.py` que simule una matriz de 1000 columnas (hipótesis) x 200 filas (muestras), donde solo 50 columnas tienen señal real embebida (diferencia de medias entre dos grupos) y el resto es ruido puro — esto sirve para practicar FDR/Bonferroni con ground truth conocido

## Al terminar
Genera un `README.md` dentro de `datasets/` que liste cada carpeta, qué dataset(s) contiene, su tamaño aproximado, y una nota de una línea sobre qué algoritmo del libro se practica ahí. Si algún dataset falló al descargar (link roto, requiere login manual, etc.), NO lo omitas silenciosamente — inclúyelo en el README bajo una sección "Pendientes / requieren acción manual" con el motivo y qué necesitas de mí para resolverlo.
