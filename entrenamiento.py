import os
import sys
import json
import csv
import shutil

from utils import *
from gepkarva import gen, Cromosoma
from dataprocessor import datos_test_train
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

import numpy as np
import pandas as pd

def añadir_fila(ruta, fila, cabecera=None):
    """Añade `fila` (lista de valores) al final del csv. Si el archivo no existe,
    lo crea y escribe antes la cabecera (si se da)."""
    nuevo = not os.path.exists(ruta)
    with open(ruta, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo and cabecera is not None:
            w.writerow(cabecera)
        w.writerow(fila)

def eliminar_datos_antiguos(ruta):
    """Elimina la carpeta `ruta` (csv y cromosomas de una ejecución anterior)
    si existe, para que un experimento repetido no acumule resultados."""
    if os.path.isdir(ruta):
        shutil.rmtree(ruta)

def best_pobl(poblacion, train, validation=None, p=80):
    r"""
    Parametros
    ----------
        - poblacion: lista de Cromosomas
        - X : matriz de datos (variables de los cromosomas)
        - y : target
    Returns
    -------
        - i : Indice del mejor individuo de la población
        - px : El percentil p de los mejores individuos
            Sobre los que podemos sesgar mutaciones y recombinaciones.
        - scores : lista de los scores de cada individuo.
    """
    # TODO : Bug 1 --> Al hacer el análisis con los mismos datos el score del train y test no coinciden:
        # Enteoria guardamos como resulltados el mejor score de hacer una regresión y apuntamos el train y test.
        # Como hemos guardado los datos con los que hemos hecho train y test en cada sample, 
        # podemos repetir los experimentos para analizar más cosas. Sin embargo, al leer el cromosoma aprendido
        # y analizar el train y test no coinciden con los que hemos obtenido
    # TODO : Bug 2 --> Al hacerlo elitista el percentil mira el 20% de los peores y los considera los mejores 
    # SOLVED: he cambiado de dirección el < px para decidir cuales de la elite mutan
    scores = []
    X, y = train
    for c in poblacion:
        Xc = c.evaluar(X)
        datos = Xc # TODO Solo utilizamos las variables aprendidas
        try:
            with np.errstate(all="ignore"):
                regresion = LinearRegression().fit(datos, y)
                if validation is None:
                    pred = regresion.predict(datos)
                    y_ref = y
                else:
                    Xval, yval = validation
                    pred = regresion.predict(c.evaluar(Xval))
                    y_ref = yval
            # Regresion degenerada (columnas colineales/saturadas): peor score
            if not np.all(np.isfinite(pred)):
                s = -np.inf
            else:
                s = r2_score(y_ref, pred)
                if not np.isfinite(s):
                    s = -np.inf
        except (ValueError, np.linalg.LinAlgError):
            s = -np.inf
        scores.append(s)

    # percentil solo sobre scores finitos (np.percentile con -inf da nan)
    finitos = [s for s in scores if np.isfinite(s)]
    px = np.percentile(finitos, p) if finitos else -np.inf
    i = int(np.argmax(scores))
    return poblacion[i], scores[i], scores, px

def test_cromosoma(c, regresion, test):
    X, y = test
    datos = np.c_[X, c.evaluar(X)]
    return regresion.score(datos, y)


def ejecutar_experimento(setup, name_exp, data, rng,
                         elite=False):
    r"""
    Cada experimento se ejecuta con los dos datasets. Para un experimento
    debemos 
    """

    p_mut = 0.4 
    p_recomb_s = 0.3; p_recomb_m = 0.3; p_recomb_c = 0.3
    p_trans_r = 0

    n_samples = setup['n_samples']; n_attr = setup['n_attr']
    h = setup['h']
    n_pobl = setup['n_pobl']; n_gener = setup['n_gener']

    p_mut = setup.get('p_mut', p_mut) # Prob mutacion
    p_recomb_s = setup.get('p_recomb_s', 
                           p_recomb_s) # Prob  recombinacion simple
    p_recomb_m = setup.get('p_recomb_m',  
                          p_recomb_m) # Prob recombinacion multipunto
    p_recomb_c = setup.get('p_recomb_c', 
                           p_recomb_c) # Prob recombinacion cromosoma
    p_trans_r = setup.get('p_trans_r', 
                          p_trans_r) # Transposicion de raiz

    validation = False
    if len(data[0]) == 3:
        validation =True
        train0, _, _ = data[0]
    else:
        train0, _ = data[0]

    n_vars = train0[0].shape[1]
    
    c_plantilla = Cromosoma(n_vars=n_vars, h=h, n_gen=n_attr)
    


    for sample in range(n_samples):
        sys.stdout.flush()
        sys.stdout.write(f'\r\033[1;32mExecuting sample {sample}\033[0m')

        # the exact output you're looking for:

        mejor_cromosoma = None
        mejor_score = 0
        resultados = {'sample': sample, 
                      'generacion': 0, 
                      'score_tr_base': 0,
                      'score_te_base': 0,
                      'score_val_base': 0,
                      'score_tr': None, 
                      'score_te': None,
                      'cromosoma': None,}

        if validation:
            train, test, val = data[sample]
        else:
            train, test = data[sample]

        regresion_base = LinearRegression().fit(train[0], train[1])
        resultados['score_tr_base'] = regresion_base.score(train[0], train[1])
        resultados['score_te_base'] = regresion_base.score(test[0], test[1])
        if validation:
            resultados['score_val_base'] = regresion_base.score(val[0], val[1])

        poblacion0 = []
        for _ in range(n_pobl):
            c = Cromosoma(n_vars=n_vars, h=h, n_gen=n_attr)
            c.aleatorio(rng)
            poblacion0.append(c)

        c_best, score, scores_best, px = best_pobl(poblacion0, train)
        if score >= mejor_score:
            mejor_cromosoma = c_best.copy()
            mejor_score = score

        if elite:
            for i in range(len(poblacion0)):
                if scores_best[i] >= px:
                    poblacion0[i].aleatorio(rng)

        generacion = 1
        while generacion < n_gener and len(poblacion0)>1:
            # Aplicamos operaciones genéticas sin competicion y
            # de manera aleatoria y sin elitismo
            # perc = int(generacion/n_gener)
            # sys.stdout.write("\n[%-20s] %d%%" % ('='*perc, 5*perc))
            # sys.stdout.flush()
            # Recombinaciones simples
            recombinations = np.flatnonzero(
                rng.random(len(poblacion0)) < p_recomb_s)
            
            pairs_recomb = rng.permutation(recombinations)
            for j in range(len(recombinations)):
                c1 = poblacion0[recombinations[j]]
                c2 = poblacion0[pairs_recomb[j]]
                recombinacion_simple(c1, c2, rng)

            # Recombinaciones multipunto
            recombinations = np.flatnonzero(
            rng.random(len(poblacion0)) < p_recomb_m)
            pairs_recomb = rng.permutation(recombinations)
            for j in range(len(recombinations)):
                c1 = poblacion0[recombinations[j]]
                c2 = poblacion0[pairs_recomb[j]]
                recombinacion_multipunto(c1, c2, rng)

            # Recombinaciones cromosoma
            recombinations = np.flatnonzero(
            rng.random(len(poblacion0)) < p_recomb_m)
            pairs_recomb = rng.permutation(recombinations)
            for j in range(len(recombinations)):
                c1 = poblacion0[recombinations[j]]
                c2 = poblacion0[pairs_recomb[j]]
                recombinacion_de_cromosomas(c1, c2, rng)

            # Mutaciones
            mutations = np.flatnonzero(
            rng.random(len(poblacion0)) < p_mut)
            for j in mutations:
                g = rng.integers(0,c_plantilla.n_gen)
                mutacion(poblacion0[j].sec_genes[g], p_mut, rng)

            # Regenerar lineales
            for c in poblacion0:
                c.regenerar_lineales(rng)

            if validation:
                c_gener, score_gener, scores_best, px = best_pobl(poblacion0, 
                                                                  train,
                                                                  val)
            else:
                c_gener, score_gener, scores_best, px = best_pobl(poblacion0, 
                                                                  train)               
            if score_gener > mejor_score:
                mejor_cromosoma = c_gener.copy()
                mejor_score = score_gener
                resultados['generacion'] = generacion
            
            if elite:
                for i in range(len(poblacion0)):
                    if scores_best[i] < px:
                        poblacion0[i].aleatorio(rng)
            generacion +=1
        
        resultados['score_tr'] = mejor_score
        # guardamos_el_mejor_cromosoma
        name_mejor_cromosoma = name_exp + f'/Cromosomas/C{sample}'
        mejor_cromosoma.guardar_cromosoma(name_mejor_cromosoma)
        resultados['cromosoma'] = name_mejor_cromosoma

        # Evaluamos en test
        Xtr, ytr = train
        Xc = mejor_cromosoma.evaluar(Xtr)
        X = Xc # Aproximamos solo con atributos aprendidos
        regresion = LinearRegression().fit(X, ytr)
        Xte, yte = test
        Xte_c = mejor_cromosoma.evaluar(Xte)
        X2 = Xte_c # Aproximamos solo con atributos aprendidos
        resultados['score_te'] = regresion.score(X2, yte)

        añadir_fila(name_exp + '.csv', 
                    list(resultados.values()),
                    list(resultados.keys()))



if __name__ == '__main__':

    # ====== SETUP ==============
    ruta_experimentos = 'experimentos_setups/just_cromosomes_2/' # Definir carpeta que queremos ejecutar
    folder = ruta_experimentos.split('/')[1]
    EXPERIMENTOS = load_experimentos(ruta_experimentos)
    # EXPERIMENTOS.pop(0)

    n_exp = 0
    seed = 123981
    rng = np.random.default_rng(seed)
    dfDiabetes = pd.read_csv("rawdata/Diabetes.csv")
    dfCalifornia = pd.read_csv("rawdata/California.csv")

    proporcion = 0.2
    samples = 5
    # Ejecutamos para diabetes
    eliminar_datos_antiguos(f'experimentos/Diabetes/{folder}/')
    eliminar_datos_antiguos(f'experimentos/California/{folder}/')

    for setup in EXPERIMENTOS:

        n_samples = setup['n_samples']
        validation = setup.get('validation',0)
        guardar_data = setup.get('save_data',False)
        name_exp = setup.get('name', n_exp)
        elite = setup.get('elite', False)
        # print(guardar_data)

        if guardar_data:
            os.makedirs(f'experimentos/Diabetes/{folder}/{name_exp}/data/', exist_ok=True)
            os.makedirs(f'experimentos/California/{folder}/{name_exp}/data/', exist_ok=True)
            
        DIABETES, CALIFORNIA = [], []
        for sample in range(n_samples):
            if validation > 0:
                dfD_train, dfD_test, dfD_Val = datos_test_train(dfDiabetes, 
                                                    test_size=proporcion,
                                                    rng = rng,
                                                    val_size=validation)
                
                dfC_train, dfC_test, dfC_Val = datos_test_train(dfCalifornia, 
                                                    test_size=proporcion,
                                                    rng=rng,
                                                    val_size=validation)

                colsD = dfDiabetes.columns
                colsC = dfCalifornia.columns
                X_Dval = dfD_Val[colsD[:-1]].to_numpy()
                y_Dval = dfD_Val[colsD[-1]].to_numpy()

                X_Cval = dfC_Val[colsC[:-1]].to_numpy()
                y_Cval = dfC_Val[colsC[-1]].to_numpy()
                if guardar_data:
                    name_dataD = f'experimentos/Diabetes/{folder}/{name_exp}/data/sample_{sample}'
                    dfD_train.to_csv(name_dataD + 'train.csv', index=False)
                    dfD_test.to_csv(name_dataD + 'test.csv', index=False)
                    dfD_Val.to_csv(name_dataD + 'tval.csv', index=False)

                    name_dataC = f'experimentos/California/{folder}/{name_exp}/data/sample_{sample}'
                    dfC_train.to_csv(name_dataC + 'train.csv', index=False)
                    dfC_test.to_csv(name_dataC + 'test.csv', index=False)
                    dfC_Val.to_csv(name_dataC + 'tval.csv', index=False)
            else:
                dfD_train, dfD_test = datos_test_train(dfDiabetes, 
                                                        test_size=proporcion,
                                                        rng = rng)
                                
                dfC_train, dfC_test = datos_test_train(dfCalifornia, 
                                                        test_size=proporcion,
                                                        rng=rng)
                colsD = dfDiabetes.columns
                colsC = dfCalifornia.columns
                if guardar_data:
                    name_dataD = f'experimentos/Diabetes/{folder}/{name_exp}/data/sample_{sample}'
                    dfD_train.to_csv(name_dataD + 'train.csv', index=False)
                    dfD_test.to_csv(name_dataD + 'test.csv', index=False)

                    name_dataC = f'experimentos/California/{folder}/{name_exp}/data/sample_{sample}'
                    dfC_train.to_csv(name_dataC + 'train.csv', index=False)
                    dfC_test.to_csv(name_dataC + 'test.csv', index=False)
                
            X_Dtr = dfD_train[colsD[:-1]].to_numpy()
            y_Dtr = dfD_train[colsD[-1]].to_numpy()
            X_Dte = dfD_test[colsD[:-1]].to_numpy()
            y_Dte = dfD_test[colsD[-1]].to_numpy()
            
            X_Ctr = dfC_train[colsC[:-1]].to_numpy()
            y_Ctr = dfC_train[colsC[-1]].to_numpy()
            X_Cte = dfC_test[colsC[:-1]].to_numpy()
            y_Cte = dfC_test[colsC[-1]].to_numpy()

            D = ((X_Dtr, y_Dtr), (X_Dte, y_Dte), (X_Dval, y_Dval)) if validation>0 else ((X_Dtr, y_Dtr), (X_Dte, y_Dte))
            C = ((X_Ctr, y_Ctr), (X_Cte, y_Cte), (X_Cval, y_Cval)) if validation>0 else ((X_Ctr, y_Ctr), (X_Cte, y_Cte))
            DIABETES.append(D)
            CALIFORNIA.append(C)



        ejecutar_experimento(
                setup,
                f'experimentos/Diabetes/{folder}/{name_exp}/{name_exp}',
                DIABETES,
                rng,
                elite=elite
            )

        ejecutar_experimento(
                setup,
                f'experimentos/California/{folder}/{name_exp}/{name_exp}',
                CALIFORNIA,
                rng,
                elite=elite
            )
        n_exp += 1