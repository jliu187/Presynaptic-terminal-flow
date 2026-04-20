#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 30 15:25:51 2025

@author: rico
"""

import pandas as pd
import os
from pathlib import Path
from matplotlib import pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from scipy.stats import norm

def crop_out_sqr_dsp_only(data):
    first_row = data.iloc[0,:]
    nan_mask = first_row.isnull()
    if not nan_mask.any():  # No NaN values found
        return data
    
    null_column_ind = nan_mask.argmax()
    return data.iloc[:, :null_column_ind]

def func(t, v, D, c):
    return (v*t)**2 + 4*D*t + c

def neg_func(t, v, D, c):
    return -(v*t)**2 + 4*D*t + c
    
def process_sheet_data(data, t_per_frame, plot = False, r_sq_thresh = 0.7, min_len = 6):
    data = crop_out_sqr_dsp_only(data)
    
    vel_list = []
    diff_list = []
    
    for column in data:
        y_data = data[column]
        y_data = y_data.dropna()
        
        if y_data.shape[0]>min_len: #only analyze data longer than 6 frames (300ms)
            x_data = t_per_frame*np.arange(0, y_data.shape[0])
        
            bounds_low = [0, 0, -np.inf]  # v>=0, D>=0, c can be negative
            bounds_high = [np.inf, np.inf, np.inf]
            popt, pcov = curve_fit(func, x_data, y_data, p0=[0.1, 0.1, 0], bounds=(bounds_low, bounds_high))
            
            #Calculate the sum of squares of residual
            ss_res=np.sum((y_data-func(x_data, *popt))**2) 
            
            #Calculate the total sum of squares
            ss_tot=np.sum((y_data-np.mean(y_data))**2)
            
            #Calculate the R-Squared
            r_squared= 1-(ss_res/ss_tot)
            
            if r_squared > r_sq_thresh:
                vel_list.append(popt[0]), diff_list.append(popt[1])
                
                if plot == True:
                    fig, ax = plt.subplots(dpi=300)
                    ax.plot(x_data, func(x_data, *popt), label = 'Fitted Curve')
                    ax.plot(x_data, y_data, label = 'Data')
                    ax.set_xlabel('Time (s)')
                    ax.set_ylabel('Squared Displacement (um^2)')
                    ax.set_title('Squared Displacement over Time (fitted to (vt)^2 + 4Dt = MSD)')
                    ax.text(0.5, 0.7, f'Velocity (um/s): {round(popt[0], 2)}, Diffusion Constant (um^2/s): {round(popt[1],2)}, R^2 = {round(r_squared, 2)}', 
                            horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
                    plt.legend()
                    plt.show()
            
            else:
                popt, pcov = curve_fit(neg_func, x_data, y_data, p0 = [0.1, 0.1, 0], bounds=(bounds_low, bounds_high))
                
                #Calculate the sum of squares of residual
                ss_res=np.sum((y_data-neg_func(x_data, *popt))**2) 
                
                #Calculate the total sum of squares
                ss_tot=np.sum((y_data-np.mean(y_data))**2)
                
                #Calculate the R-Squared
                r_squared= 1-(ss_res/ss_tot)
                
                if r_squared > r_sq_thresh:
                    vel_list.append(popt[0]), diff_list.append(popt[1])
                    
                    if plot == True:
                        fig, ax = plt.subplots(dpi=300)
                        ax.plot(x_data, neg_func(x_data, *popt), label = 'Fitted Curve')
                        ax.plot(x_data, y_data, label = 'Data')
                        ax.set_xlabel('Time (s)')
                        ax.set_ylabel('Squared Displacement (um^2)')
                        ax.set_title('Squared Displacement over Time (fitted to -(vt)^2 + 4Dt = MSD)')
                        ax.text(0.5, 0.7, f'Velocity (um/s): {round(popt[0], 2)}, Diffusion Constant (um^2/s): {round(popt[1],2)}, R^2 = {round(r_squared, 2)}', 
                                horizontalalignment='center', verticalalignment='center', transform = ax.transAxes)
                        plt.legend()
                        plt.show()
            
    
    return vel_list, diff_list

#Main analysis script
folder_path = Path('../data/msd_data') # Replace with your folder path

no_filo_vel = [] #particle velocities for AZ w/o filopodia
filo_vel = [] #particle velocities for AZ w/ filopodia

no_filo_diff = [] #diffusion coefficients for AZ w/o filopodia
filo_diff = [] #diffusion coefficients for AZ w/ filopodia

t_per_frame = 0.05 #time per frame in seconds

for file_path in folder_path.iterdir():
    
    if file_path.is_file():
        print(f"File found: {file_path.name}")
        
        data_dict = pd.read_excel(Path(folder_path, file_path.name), sheet_name = None)
        
        for key in data_dict.keys(): 
                if 'no' in key.lower():
                    print(f"  Processing sheet: {key}")
                    vel_list, diff_list = process_sheet_data(data_dict[key], 
                                                             t_per_frame = t_per_frame)
                    no_filo_vel.extend(vel_list)
                    no_filo_diff.extend(diff_list)
                
                elif 'filo' in key.lower():
                    print(f"  Processing sheet: {key}")
                    vel_list, diff_list = process_sheet_data(data_dict[key], 
                                                                        t_per_frame = t_per_frame)
                    filo_vel.extend(vel_list)
                    filo_diff.extend(diff_list)

#Plotting code:

#Plot filtered particle velocity data
no_filo_vel = np.array(no_filo_vel)
no_filo_vel_filter = no_filo_vel[no_filo_vel>1e-5] #remove trajectories with negligible particle velocity

filo_vel = np.array(filo_vel)
filo_vel_filter = filo_vel[filo_vel>1e-5] #remove trajectories with negligible particle velocity

X = filo_vel_filter.reshape(-1, 1)

# Fit two-Gaussian mixture
gmm = GaussianMixture(n_components=2, covariance_type='full', init_params = 'random_from_data', random_state = 35, tol = 1e-3, max_iter = 100).fit(X)
plt.rcParams.update({'font.size': 22})

plt.figure(dpi=600, figsize = (12, 6))
# Histogram of data
plt.hist(X, bins=np.linspace(X.min(), X.max(), 21), density=True, alpha=0.6, color='skyblue', edgecolor='black')
bins = np.linspace(X.min(), X.max(), 60)

pdflist = []
# PDF for two-Gaussian mixture
pdf2 = np.zeros_like(bins)
for weight, mean, covar in zip(gmm.weights_, gmm.means_.ravel(), gmm.covariances_.ravel()):
    pdf_component = weight * norm.pdf(bins, mean, np.sqrt(covar))
    plt.plot(bins, pdf_component, lw=2)
    pdflist.append(pdf_component)
    print(f'Number of Samples: {len(X)*weight}')
    print(f'Mean: {mean}')
    print(f'SD: {np.sqrt(covar)}')
    pdf2 += pdf_component

plt.plot(bins, pdf2, '--', lw=2)
pdflist.append(pdf2)
plt.title('Particle velocities (Synapses w/ filopodia)')
plt.xlabel('Particle velocity (um/s)')
plt.ylabel('Normalized Frequency')
plt.savefig('/results/gaussian_mixture_particle_velocities_with_filopodia.jpg')

X = no_filo_vel_filter.reshape(-1, 1)

# Fit two-Gaussian mixture
gmm = GaussianMixture(n_components=2, covariance_type='full', init_params = 'random_from_data', random_state = 15, tol = 1e-3, max_iter = 100).fit(X)
plt.rcParams.update({'font.size': 22})

plt.figure(dpi=600, figsize = (12, 6))
# Histogram of data
plt.hist(X, bins=np.linspace(X.min(), X.max(), 21), density=True, alpha=0.6, color='skyblue', edgecolor='black')

bins = np.linspace(X.min(), X.max(), 60)

pdflist = []
# PDF for two-Gaussian mixture
pdf2 = np.zeros_like(bins)
for weight, mean, covar in zip(gmm.weights_, gmm.means_.ravel(), gmm.covariances_.ravel()):
    pdf_component = weight * norm.pdf(bins, mean, np.sqrt(covar))
    plt.plot(bins, pdf_component, lw=2)
    pdflist.append(pdf_component)
    print(f'Number of Samples: {len(X)*weight}')
    print(f'Mean: {mean}')
    print(f'SD: {np.sqrt(covar)}')
    pdf2 += pdf_component

plt.plot(bins, pdf2, '--', lw=2)
plt.title('Particle velocities (Synapses w/o filopodia)')
plt.xlabel('Particle velocity (um/s)')
plt.ylabel('Normalized Frequency')
plt.savefig('/results/gaussian_mixture_particle_velocities_no_filopodia.jpg')
