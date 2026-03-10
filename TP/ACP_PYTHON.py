#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Apr 20 11:28:29 2019

@author: FAK
"""

import pandas as pd
from fanalysis.pca import PCA
#from sklearn.decomposition import PCA

import numpy as np

#%matplotlib inline

#df = pd.read_table("pca_data.txt", header=0, index_col=0, delimiter="\t", encoding="utf-8")
#df1=pd.read_table("Jan_2006.txt", header=0, index_col=0, delimiter="\t", encoding="utf-8")
#df = pd.read_table("exa.txt", header=0, index_col=0, delimiter="\t", encoding="utf-8")
df1=pd.read_csv("Jan_2006.txt",sep='\s+',index_col=0,header=0)


df=df1.iloc[:,3:7]
df.columns=['Vitesse', 'Direction', 'Temperature', 'Humidite'] #
df.index=np.arange(742) 


print(df)

X = df.iloc[:, 0:4]
X=np.array(X)

my_pca = PCA(std_unit=True, row_labels=df.index.values, col_labels=df.columns.values[0:4])

my_pca.fit(X)

print(my_pca.eig_)


my_pca.plot_eigenvalues()

my_pca.plot_eigenvalues(type="percentage")



my_pca.plot_eigenvalues(type="cumulative")

df_rows = my_pca.row_topandas()

print(df_rows)

# Coordonnées des points lignes
print(my_pca.row_coord_)



# Contributions des points lignes
print(my_pca.row_contrib_)


# Cos2 des points lignes
print(my_pca.row_cos2_)


df_cols = my_pca.col_topandas()

print(df_cols)


# Coordonnées des points colonnes
print(my_pca.col_coord_)


# Contributions des points colonnes
print(my_pca.col_contrib_)

# Cos2 des points colonnes
print(my_pca.col_cos2_)




# Cercle des corrélations
# Les paramètres de la méthode correlation circle indiquent que ce sont les axes 1 et 2 qui sont ici représentés
my_pca.correlation_circle(num_x_axis=1, num_y_axis=2)

# Mapping des points lignes
my_pca.mapping_row(num_x_axis=1, num_y_axis=2)
