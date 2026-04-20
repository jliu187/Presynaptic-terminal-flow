# -*- coding: utf-8 -*-
"""
Created on Tue Apr 15 16:31:37 2025

@author: Rico's Account
"""

import numpy as np
import math
from matplotlib import pyplot as plt
from scipy.integrate import solve_ivp, cumulative_trapezoid

def integral(t, z, plot = False): 
    
    if plot == True:
        plt.plot(t, z, color = 'red')
        plt.show()
    
    y = cumulative_trapezoid(z, t, initial = 0)
    
    return y

def inverse(t, z, y):
    
    x = np.interp(y, z, t, left = -99, right = -99)
    
    if np.any(x==-99):
        raise Exception("Max Error Exceeded, try increasing max_dt")
        
    return x

