# Welcome to the ML-MSc-capstone-project wiki!

* Helena García Mieres
* Guillem Molina Galera
* Adrián García Hermoso


# Capstone project: 
# HACIA UN ALGORITMO DE SELECCIÓN AUTOMÁTICA DE CARACTERÍSTICAS PARA MODELOS CLASIFICADORES DE ML: INVESTIGACIÓN DE ESTRATEGIAS DE AGRUPACIÓN DE VARIABLES Y REDUCCIÓN DE LA DIMENSIONALIDAD


## 1) Contexto: qué nos motivó a realizar este tipo de trabajo
En machine learning, la selección de características (_features_) o variables predictoras de un determinado _outcome_ o variable a predecir, suele hacerse mediante procedimientos manuales, es decir, es el científico de datos el que manualmente hace diversas exploraciones y análisis de datos, para ir incluyendo una a una las variables predictoras en el modelo. Este proceso puede consumir mucho tiempo y recursos, además de depender altamente de tener conocimiento experto en el campo del modelo que se está creando.

Sin embargo, muchas veces podemos trabajar en temáticas alejadas de nuestro conocimiento y no disponer de una fuente de conocimiento experto que confirme que la inclusión de determinadas características tenga sentido o no.

Otra situación en la que puede ser útil automatizar la selección de características es cuando nos dan una base de datos sin un codebook adecuado que explique qué es cada variable, o incluso datasets en los que los nombres de las variables no den ninguna información sobre su naturaleza (e.g. "v1", "v2", "v3",... ).

En este contexto, es donde planteamos investigar para generar un algoritmo para automatizar el proceso de selección de características mediante técnicas estadísticas y simulando lo más posible el conocimiento experto. En nuestro caso, para entrenar un clasificador.



## 2) Base de datos inicial con la que entrenar el algoritmo: datos de 2021 de la Behavioral Risk Factor Surveillance System (BRFS)

La BFRS es el principal sistema nacional de encuestas telefónicas relacionadas con la salud que recopila datos estatales sobre los residentes en EE.UU. en relación con sus comportamientos de riesgo para la salud, las enfermedades crónicas y el uso de servicios médicos de atención primario. Establecido en 1984 con 15 estados, el BRFSS recoge ahora datos en los 50 estados. El BRFSS realiza más de 400.000 entrevistas a adultos cada año, lo que lo convierte en el mayor sistema de encuestas sanitarias realizadas de forma continua en el mundo.

Para entrenar nuestro clasificador, elegimos como variable a predecir la presencia de un diagnóstico de diabetes: target = "DIABETE4" en la base de datos

El resto de variables, en torno a 80, se utilizaron como características potenciales para el modelo. Siendo todas variables relacionadas con aspectos sociodemográficos, percepción subjetiva de salud, diagnósticos de otras enfermedades, usos de servicios médicos, o hábitos de vida.

En este output se ve un resumen de las mismas:
Index(['X.STATE', 'SEXVAR', 'GENHLTH', 'PHYSHLTH', 'MENTHLTH', 'POORHLTH',
       'HLTHPLN1', 'PERSDOC2', 'MEDCOST', 'CHECKUP1', 'EXERANY2', 'SLEPTIM1',
       'CVDSTRK3', 'ASTHMA3', 'ASTHNOW', 'CHCSCNCR', 'CHCOCNCR', 'CHCCOPD2',
       'HAVARTH4', 'ADDEPEV3', 'CHCKDNY2', 'DIABETE4', 'DIABAGE3', 'LASTDEN4',
       'RMVTETH4', 'EDUCA', 'CHILDREN', 'WEIGHT2', 'HEIGHT3', 'DEAF', 'BLIND',
       'DECIDE', 'DIFFWALK', 'DIFFDRES', 'DIFFALON', 'SMOKE100', 'SMOKDAY2',
       'USENOW3', 'ALCDAY5', 'DRNK3GE5', 'MAXDRNKS', 'FLUSHOT7', 'FALL12MN',
       'SEATBELT', 'HIVRISK5', 'CIMEMLOS', 'ECIGNOW', 'LCSFIRST', 'LCSLAST',
       'LCSNUMCG', 'X.AGEG5YR', 'X.AGE80', 'X.INCOMG', 'MARITAL.1',
       'MARITAL.2', 'MARITAL.3', 'MARITAL.4', 'MARITAL.5', 'MARITAL.6',
       'RENTHOM1.1', 'RENTHOM1.2', 'RENTHOM1.3', 'EMPLOY1.1', 'EMPLOY1.2',
       'EMPLOY1.3', 'EMPLOY1.4', 'EMPLOY1.5', 'EMPLOY1.6', 'EMPLOY1.7',
       'EMPLOY1.8', 'X.IMPRACE.1', 'X.IMPRACE.2', 'X.IMPRACE.3', 'X.IMPRACE.4',
       'X.IMPRACE.5', 'X.IMPRACE.6', 'VO_CORAZON'],
      dtype='object')


El reto era pues, elaborar un algoritmo o procedimiento para automatizar reducir el dataset de 80 características a un set reducido de las variables mejor predictoras del modelo.

## 3) ¿Existen ya librerías que ayuden a automatizar la selección de características? La librería featurewiz

Nuestro primer paso fue explorar si ya existían opciones para esta tarea. Y dimos con la librería featurewiz: https://github.com/AutoViML/featurewiz 

Esta librería hace selección de características en dos pasos: con el algoritmo SULOV para eliminar variables redundante, y un modelo XGBoost recursivo para seleccionar las más importantes.

Utiliza un código corto, que implementamos como sigue:

`target = 'DIABETE4'
import featurewiz as fwiz
outputs = fwiz.featurewiz(dataname=df, target=target, corr_limit=0.85, verbose=2, sep=',', 
		header=0, 
		dask_xgboost_flag=False, nrows=None, skip_sulov=False, skip_xgboost=False)`

Dicho código se ejecutó en 1m38s y dio el siguiente output:

_*Selected 37 important features. Too many to print...
Total Time taken for featurewiz selection = 92 seconds
Output contains a list of 37 important features and a train dataframe*_

Este algoritmo redujo el dataset de 74 características a 37 en menos de dos minutos, y todas ellas con bastante sentido (e.g., el índice de masa corporal es un conocido predictor de la diabetes).

Aunque hace un buen trabajo inicial; sin embargo, 37 características siguen siendo demasiadas para un modelo final, ni tampoco las agrupa como si fuese un experto. 
Nuestro reto era hacer un algoritmo para automatizar la selección completa, y que además inicialmente las agrupase.


## 4) Investigación inicial de técnicas

Investigamos sobre los siguientes procedimientos y con las siguientes fuentes:
* Técnicas de selección de características: https://www.kaggle.com/code/prashant111/comprehensive-guide-on-feature-selection/notebook 
* Técnicas de reducción de la dimensionalidad y agrupación de características: https://www.kaggle.com/learn/feature-engineering
* Técnicas de explicabilidad: https://www.kaggle.com/learn/machine-learning-explainability

## 5) Técnicas discutidas y descartadas

* Agrupación de características: Principal Component Analysis**
Lo valoramos como una opción para reducir el set de características, pero fue descartada porque los factores creados con un PCA son difíciles de interpretar. Queríamos una técnica que facilitase la interpretabilidad de nuestro output final de características, por lo que optamos por usar _clustering_ como técnica para agruparlas.

* Técnicas de explicabilidad
Nos parecieron una opción muy interesante, especialmente los valores shapley, para automatizar la parte de extraer las mejores variables predictoras. Fueron finalmente descartadas por su elevado coste computacional y porque necesitan de un modelo ya entrenado para computarse. Estas técnicas son más útiles en las fases finales para refinar la selección ya hecha de características y mejorar un poco las métricas del modelo final.

Queríamos técnicas computacionalmente eficientes y previas a entrenar un modelo. 

## 6) Procedimiento de creación del algoritmo

Pasos para seleccionar características:

1. Preprocessado: feature engineering y estandarización del dataset
2. Agrupación de características: cluster de variables
3. Selección del número óptimo de clusters
4. Selección de los "mejores representantes" de cada clúster
   4.1. Algoritmo basado en Feature Forward Selection mediante Random Forest
   4.2. Algoritmo basado en Información Mutua
5. Función para automatizar la generación de combinaciones de características
6. Obtener la combinación con el mejor valor en la métrica que nos interese

### 1. Preprocesado: feature engineering y estandarización del dataset

Dado que contábamos con un dataset ya limpio y preprocesado, los cambios a implementar en esta fase fueron mínimos:

* Feature engineering: creamos la variable 'BMI_WHO', que es el índice de masa corporal, calculado en base a las variables de peso y altura del dataset. Lo creamos en dos pasos, primero el valor numérico, y luego dividido en categorías (peso normal, sobrepeso, obesidad I, etc...). 
* Partición del dataset en train, test y validation: al contar con un dataset muy grande (N > 400,000) dividimos el mismo en conjuntos de train, test y validation en proporción 60-20-20.
* Estandarización del dataset: como paso previo e imprescindible a crear clústeres o incluso para calcular la Información Mutua (paso 4), es necesario estandarizar el dataset en cada una de las particiones. Para lo cual utilizamos el método StandardScaler().
* Transponer filas y columnas: Para hacer clustering de variables en vez de personas/casos/observaciones, hay que transponer filas y columnas, de este modo, las variables pasan a ser las "observaciones" y las personas, características similares en función de los que luego crear los clústeres.

### 2. Agrupación de variables: clustering

Utilizamos el algoritmo KMeans para elaborar clústeres una vez hecha la estandarización y transposición del dataset. 
1. Definición de índices de calidad de los clusters: Silhouette Coefficient, Calinski-Harabasz Index, Davies-Bouldin Index y Dunn Index.
2. Creación de un bucle para computar de 2 a 9 clústeres, con los hiperparámetros fijados en init= k-means++ y máximo 100 iteraciones. En este bucle adjuntamos ya líneas de código para añadir columnas al dataset con los clústeres, así como visualizaciones de la frecuencia de variables por cada clúster y los resultados de los índices/métricas de calidad de los clústeres.

En una primera aproximación, seleccionamos de modo manual el número óptimo de clústeres, en base a observar en qué punto los índices de calidad de la solución no mejoraban más o incluso daban el salto a empeorar.

Dado esto, para un análisis preliminar del sentido de los clústeres, elegimos la distribución de 8 clústeres y la almacenamos en un diccionario:
![image](https://github.com/gmolinga/ML-MSc-capstone-project/assets/137278754/3da4c426-87a8-41bd-a7fb-1bb5ac5d82ff)

El output del diccionario fue así: 
* Valor: 4 - Filas: ['X.STATE', 'MARITAL.5', 'RENTHOM1.2', 'RENTHOM1.3', 'EMPLOY1.4', 'EMPLOY1.6', 'X.IMPRACE.2', 'X.IMPRACE.3', 'X.IMPRACE.4', 'X.IMPRACE.5', 'X.IMPRACE.6']
* Valor: 7 - Filas: ['SEXVAR', 'SEATBELT', 'EMPLOY1.5']
* Valor: 1 - Filas: ['GENHLTH', 'HLTHPLN1', 'CHECKUP1', 'EXERANY2', 'SLEPTIM1', 'LASTDEN4', 'EDUCA', 'FLUSHOT7', 'X.INCOMG', 'MARITAL.1', 'RENTHOM1.1']
* Valor: 2 - Filas: ['PHYSHLTH', 'MENTHLTH', 'POORHLTH', 'MEDCOST', 'ASTHMA3', 'ASTHNOW', 'ADDEPEV3', 'BLIND', 'DECIDE', 'DIFFDRES', 'DIFFALON', 'SMOKDAY2', 'FALL12MN', 'CIMEMLOS', 'MARITAL.4', 'EMPLOY1.3', 'EMPLOY1.8']
* Valor: 6 - Filas: ['PERSDOC2', 'CVDSTRK3', 'CHCSCNCR', 'CHCOCNCR', 'CHCCOPD2', 'HAVARTH4', 'CHCKDNY2', 'RMVTETH4', 'DEAF', 'DIFFWALK', 'X.AGEG5YR', 'MARITAL.2', 'MARITAL.3', 'EMPLOY1.7', 'X.IMPRACE.1', 'VO_CORAZON']
* Valor: 5 - Filas: ['CHILDREN', 'USENOW3', 'ALCDAY5', 'DRNK3GE5', 'MAXDRNKS', 'HIVRISK5', 'ECIGNOW', 'MARITAL.6', 'EMPLOY1.1', 'EMPLOY1.2']
* Valor: 0 - Filas: ['WEIGHT2', 'HEIGHT3', 'BMI_WHO']
* Valor: 3 - Filas: ['SMOKE100', 'LCSFIRST', 'LCSLAST', 'LCSNUMCG']

Esta primera exploración nos permitió confirmar que la idea de agrupar las variables mediante clustering era adecuada. Aunque no es sustituto del conocimiento experto, utilizar clustering para agrupar variables por su similar comportamiento en el dataset parece una buena estrategia en ausencia de este.
A modo de ejemplos: 
* El cluster 0 agrupa las variables de peso, altura, y el BMI (índice de masa corporal). A más altura, hay tendencia a tener también mayor peso, y el BMI es un cómputo del peso y la altura
* El cluster 3 agrupa variables que parecen representar a personas con problemas de salud y pobre funcionalidad, pues son todas variables que tienden a puntuar positivo en este perfil de paciente: pobres percepciones subjetivas de salud física, mental y general (PHYSHLTH, MENTHLTH, POORHLTH), asma ('ASTHMA3', 'ASTHNOW'), ceguera (BLIND), presencia de dificultades funcionales para actividades cotidianas (DIFFALON), vestirse (DIFFDRES), o en lo cognitivo (DECIDE) o haber tenido caídas (FALL12MN).
* El cluster 3 agrupa 4 variables sobre el consumo de tabaco, como que este sea elevado (SMOKE100), edades a las que empezó y dejó de fumar ('LCSFIRST', 'LCSLAST'), o número de cigarrillos que fuma actualmente (LCSNUMCG)

A continuación añadimos la visualización de los clústeres de características utilizando técnicas de reducción de dimensionalidad:

- TSNE

![TSNE visualization](https://github.com/gmolinga/ML-MSc-capstone-project/blob/main/documentation/assets/tsne-visualization.png)

- UMAP

![UMAP visualization](https://github.com/gmolinga/ML-MSc-capstone-project/blob/main/documentation/assets/umap-visualization.png)

### 3. Selección del número óptimo de clusters

En el análisis anterior, obtenemos los siguientes índices:
- Silhouette Coefficient
- Calinski-Harabasz Index
- Davies-Bouldin Index
- Dunn Index

Estos índices, tratan de discriminar los clusters, seleccionando aquellos con un mejor comportamiento en cuanto a su clasificación. En general, estos índices buscan que la distancia entre puntos dentro del cluster sea la mínima posible, y que la distancia con puntos de otros clusters sea alta. 

El planteamiento inicial, era desarrollar un código que fuese capaz de, teniendo en cuenta los cuatro índices, seleccionar el número de clusters óptimo. Finalmente, se descartó debido a que realizar una media o asignar una puntuación según el índice, nos podía llevar a resultados erróneos. Como ejemplo, imaginemos que el índice A y el índice B nos dicen que lo óptimo son 4 clusters y los índices C y D nos dicen 8 clusters. Si tomásemos la media, serían 6 clusters. 6 clusters no es la selección óptima, dado que lo óptimo serían 4 u 8 clusters, y probablemente, haya más agrupaciones de clusters que sean mejores que la escogida.

Por ello, teniendo en cuenta que el coeficiente de silueta es el coeficiente que se utiliza de forma más generalizada, y que, seleccionando un índice, tendremos una decisión más clara, se ha optado por tener en cuenta este coeficiente para seleccionar el número de clusters óptimo.

Para esta clasificación automática, el código busca en la tabla de índices cual es el cluster que ha conseguido obtener un mejor comportamiento, y lo guarda en una variable. Con ello, cada vez que el código necesite conocer el número de clusters a informar, tendrá la referencia.
En nuestro caso, dicho código encuentra que la mejor solución es aquella que agrupa las variables en 8 clústeres, cumpliendose lo que habíamos observado manualmente.

![image](https://github.com/gmolinga/ML-MSc-capstone-project/assets/137278754/5427aeec-4427-42f0-9789-6b517dfe7d91)


### 4. Selección de los "mejores representantes" de cada clúster: 

Se realizan dos tipos distintos de selección de variables. Por defecto, si ejecuta con el automático, se realizará el algoritmo basado en Feature Forward Selection mediante Random Forest.

#### 4.1. Algoritmo basado en Feature Forward Selection mediante Random Forest

Para realizar la mejor combinación de características, se ha trabajado en combinar Random Forest, con la metodología FeatureForwardSelection a través de clusters. El objetivo de ello, es realizar un enfoque híbrido, que pueda por ello adaptarse a diversos conjuntos de datos. 

Por ello, se seleccionará la variable de cada cluster que tenga mayor AUC en el modelo. Una vez seleccionada, se añadirá al modelo, y se probará dicha variable con las del siguiente cluster, quedándonos con la que mejor se adapte a este.

Los pasos que realiza el código son los siguientes
   1. Se realiza una comprobación del número de variables de cada cluster. Se iterará, como máximo, el número de veces que coincida con el total de 
      variables del cluster más reducido. Por ejemplo, si tenemos 4 clusters, de 4,6,3 y 6 variables, se iterará un máximo de 3 veces, dado que será el 
      máximo de veces que podremos pasar por cada uno de los clusters.
   2. Para el primer cluster, el código prueba, mediante random forest, cual es la variable que tiene un mayor AUC. Esta variable, será por tanto, 
      la que mejor prediga del cluster. Se almacena en la variable "variables_escogidas".
   3. Para el segundo cluster, el código añade, a parte de la variable del segundo cluster, aquellas que estén incluidas en la lista de  
      "variables_escogidas". Nos quedaremos por tanto, con aquella variable, que combinada con las que ya han sido seleccionadas, de un mejor AUC.
   4. Para los siguientes clusters el comportamiento es el mismo que en el segundo cluster.
   5. Una vez finalizada la ronda, y habernos quedado con la mejor variable de cada cluster, se repite el ciclo.
  
El ciclo parará cuando: 
- El AUC del modelo no mejore al añadir la mejor variable disponible del cluster. Teniendo en cuenta que es posible que uno de los clusters no 
  mejore el modelo, pero los que vengan detrás si, se han permitido un total de 2 strikes, parándose el código tras el tercero. Además, este stopper solo 
  actuará a partir de la segunda vuelta de asignación de variables. Por ello, a partir de la segunda vuelta, la tercera vez que el AUC del modelo 
  con la nueva variable introducida sea inferior al que teníamos, se parará la ejecución.
- Lleguemos a la cantidad tope de variables (hemos seleccionado un límite de 20 variables predictoras)
- Se agoten las variables a seleccionar (en este caso, teniendo en cuenta que tenemos 8 clusters, y que el mínimo de variables por cluster son 3, 
  tendríamos 24 como máximo. Dado que el stopper de variables lo tenemos en 20, este límite no nos afectaría en el caso analizado)

#### 4.2 Algoritmo basado en Información Mutua
Existen múltiples técnicas para reducir el espacio dimensional de características. Una vez agrupadas nuestras casi 80 características en clústeres, necesitábamos un método de selección de aquellas más relevantes para el predictor de interés. Buscábamos un método sencillo, eficiente computacionalmente y que fuese independiente de la selección del modelo a entrenar posteriomente.

Dadas estas premisas, probamos a elaborar un bucle que hiciese extracción de las variables de cada clúster más relacionadas con el predictor en base a la Información Mutua (MI). La MI es un método univariado de medición de relaciones entre variables, similar a la correlación, pero con la ventaja frente a esta de que capta tanto relaciones lineales como no lineales.
Una vez estandarizada tiene las siguientes ventajas: es fácil de usar e interpretar, económica a nivel computacional, y resistente al sobreajuste.

El bucle implementado indicaba extraer características de cada clúster en base al 50% de características con mayor valor estandarizado de MI con el predictor y guardarlas en un diccionario. Como resultado, este bucle reducía el número de variables de 78 a 35. Número similar de características al alcanzado con la librería featurewiz antes descrita.

Aquí tenemos un ejemplo de output de dicho bucle, donde las keys indican el clúster, y los valores son las listas de variables seleccionadas:

{4: ['RENTHOM1.2', 'MARITAL.5', 'X.IMPRACE.4', 'X.IMPRACE.5', 'EMPLOY1.6'],
 7: ['SEXVAR'],
 1: ['GENHLTH', 'CHECKUP1', 'EXERANY2', 'FLUSHOT7', 'MARITAL.1'],
 2: ['PHYSHLTH', 'EMPLOY1.8', 'DIFFALON', 'FALL12MN', 'DIFFDRES', 'DECIDE'],
 6: ['X.AGEG5YR',
  'DIFFWALK',
  'HAVARTH4',
  'RMVTETH4',
  'VO_CORAZON',
  'EMPLOY1.7'],
 5: ['EMPLOY1.1', 'MAXDRNKS', 'ALCDAY5', 'CHILDREN', 'DRNK3GE5'],
 0: ['BMI_WHO'],
 3: ['SMOKE100', 'LCSNUMCG']}

A modo de ejemplo, el clúster 0 contenía anteriormente otras variables como el peso. Sin embargo, el índice de masa corporal (BMI_WHO), una medida que relaciona peso con altura, suele ser tradicionalmente más informativo que el peso para enfermedades y otros asuntos de salud. Podemos comprobar cómo la MI capta esta asunción e indica que el BMI tiene un valor de MI que la variable peso, seleccionándola sobre esta.

### 5. Función para automatizar la generación de combinaciones de características

Un paso interesante cuando generamos el espacio dimensional predictor de nuestra variable objetivo, es generar la mejor combinación de variables, es decir, aquella en que se incluyen las variables que, en conjunto, hacen una mejor predicción del resultado. Este procedimiento también suele ser manual, por lo que nos propusimos automatizarlo en dos pasos.

El primero, es generar las combinaciones, para lo cual intentamos automatizarlo con la función `def get_custom_combinations(grouped_cols_list,max_sizes_list,n_min=None,n_max=None):`

Esta función genera todas las combinaciones posibles de variables de los grupos especificados, limitando el número de variables de cada grupo en función de max_sizes_list. Cada combinación debe tener como mínimo n_variables mínimas y como máximo n_variables máximas.

La dificultad de esta función es que puede llegar a crear millones de combinaciones de variables, aumentando el número exponencialmente según aumenta el espacio temporal.

Una solución que probamos aquí fue optimizarla incluyéndole un generador. Los generadores son útiles cuando trabajamos con grandes cantidades de datos que no queremos cargar todos a la vez en la memoria. En lugar de devolver todos los resultados a la vez (como haría una función normal), un generador 'produce' los resultados uno por uno, y solo calcula el próximo resultado cuando se le solicita.



### 7. Obtener la combinación con el mejor valor en la métrica que nos interese

El último paso, quizá el más sencillo a nivel de cómputo de todos, es automatizar la selección de la combinación de características que haga mejor predicción de nuestra variable objetivo, en la métrica que sea de interés.
En nuestro caso, al ser un clasificador, y de clases bastante desbalanceadas, elegimos el valor de área bajo la curva (AUC). El es un buen índice del rendimiento de un clasificador porque tiene en cuenta la capacidad del clasificador para discriminar entre clases en todo el rango de posibles umbrales de clasificación.
El AUC es preferible en muchos casos porque es independiente del umbral de clasificación y proporciona una evaluación global del rendimiento del clasificador. Además, el AUC es robusto ante desequilibrios en la distribución de las clases y es útil cuando las tasas de falsos positivos y falsos negativos tienen un costo desigual.

Un valor de AUC cercano a 1 indica un buen rendimiento del clasificador, ya que significa que tiene una alta sensibilidad y una baja tasa de falsos positivos en comparación con otros clasificadores.

El siguiente código selecciona, en la tabla de combinaciones creada, aquella con el mejor valor en el AUC, y el output generado devuelve una lista con las características de dicho AUC.

![image](https://github.com/gmolinga/ML-MSc-capstone-project/assets/137278754/9e38564f-daad-4c45-8b80-ad2eb94230c2)


# 7) Otras soluciones intentadas

**Para la fase 2, creación de clúster de variables. Realizamos tres primeros análisis que no condujeron a soluciones óptimas.**

En una primera instancia, aplicamos GridSearch() para buscar los mejores hiperparámetros para el Kmeans(). Aunque esto en sí es adecuado, implicaba un coste computacional elevado, haciendo que el cálculo de los clústeres fuese durante un promedio de 1h por cada solución de clústeres (2,3,4,5... clústeres). Tras correr el cálculo en varias ocasiones, observamos que los mejores hiperparámetros eran constantemente k-means++ y 100 iteraciones, por lo que para reducir el tiempo de cómputo en el bucle para calcular 2 a 9 clústeres, fijamos los hiperparámetros en esos valores.

El segundo análisis que no condujo a una solución adecuada, fue realizar el cálculo de los clústeres tras haber hecho un doble proceso de estandarización del dataset durante el pre-procesado. Es decir, realizamos una primera estandarización antes de hacer la transposición del dataset, realizamos la transposición, y seguidamente hicimos una segunda estandarización. Realizamos esto siguiendo la lógica de considerar que la estandarización debía hacerse por columnas.
Sin embargo, esta solución condujo a un probable problema de sobreajuste. El cómputo de los clúster generaba clústeres, no importaba el número de ellos, en los que todas las variables tendían a agruparse en un 1-2 clúster, distribuyéndose algunas de modo residual en los otros. Un ejemplo de los _outputs_ resultantes de esta exploración puede observarse en la siguiente figura:

![image](https://github.com/gmolinga/ML-MSc-capstone-project/assets/137278754/890ee73c-a803-4273-89fa-f5b06979f6a1)

Finalmente, un tercer análisis fue realizar la creación de clústeres mediante el enfoque alternativo del K-means Espectral, el cual tiene en cuenta la correlación entre variables. Viendo los resultados de estas agrupaciones, en todas  hay un clúster que absorbe la gran mayoría de variables, perdiendo diferenciación y clasificando únicamente aquellas variables que son muy características. Analizando los índices de la agrupación mediante K-Means espectral, vemos que todos los índices presentan un peor comportamiento que si realizamos el proceso de clusterización por K-Means.


# 8) Próximos pasos tras la entrega del Capstone Project

### Validar el procedimiento en 3-4 datasets de diferente naturaleza de datos

La validación de nuestro procedimiento en diversos conjuntos de datos es esencial para asegurar su capacidad de generalización. Cuando desarrollamos un algoritmo de aprendizaje automático en Python, o en cualquier otro lenguaje, estamos creando una herramienta que buscamos sea capaz de interpretar y aprender de los datos para hacer predicciones o inferencias. Si solo probamos nuestro algoritmo en un único dataset, podemos caer en sobreajuste, donde nuestro algoritmo se vuelve muy bueno para analizar ese conjunto de datos específico, no siendo capaz de generalizar a otros, y limitando por ello su aplicabilidad en diferentes contextos. Al probar en varios datasets, evaluamos y mejoramos su adaptabilidad y versatilidad, incrementando su fiabilidad y utilidad en variados casos de uso.

### Convertir el procedimiento en una librería de python

Una vez definido el procedimiento final al completo y validado en varios datasets, nuestro siguiente paso sería convertirlo en una librería para python.

Para ello, tendríamos que seguir pasos como los siguientes:
1. Convertir los bucles pendientes en funciones
2. Crear paquetes: para esto, debemos organizar las funciones en uno o más archivos `.py`, conocidos como módulos, y almacenarlos en una carpeta con un archivo `__init__.py` para que python reconozca la carpeta como un paquete. 
`nombre_de_carpeta/`
    `__init__.py`
    `my_functions.py`
3. Crear la librería: para que otros puedan distribuir e instalar nuestro paquete, faltaría añadirle un archivo `setup.py`  en el directorio raíz de nuestro proyecto, y en este describir en qué consiste el mismo (nombre, la versión, la descripción, las dependencias, etc.)

# 9) Conclusiones

Durante la realización de este trabajo final de postgrado, hemos diseñado y desarrollado un los primeros pasos hacia un algoritmo eficaz para la selección automática de características, que facilitaría la construcción de clasificadores más precisos y eficientes. 

Una selección adecuada de características puede mejorar significativamente la precisión del clasificador, reducir el tiempo de entrenamiento y hacer que el modelo final sea más interpretable. Este trabajo destaca la importancia de la selección de características en el aprendizaje automático y demuestra que la programación eficiente puede mejorar la eficacia de estas técnicas. Al mirar hacia el futuro, vemos un gran potencial para la mejora y expansión de este algoritmo, permitiendo su aplicación en conjuntos de datos más grandes y en una variedad de campos.
