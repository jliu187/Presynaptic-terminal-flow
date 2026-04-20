# -*- coding: utf-8 -*-
"""
Created on Tue Apr  8 19:14:29 2025

@author: Rico's Account
"""
import numpy as np
from matplotlib import pyplot as plt
from functions import integral, inverse

def spike_train(time, pulse_width, t1 = 5, t2 = 100, A1 = 0.95, A2 = 0.05, plot = False):
    
    if np.isscalar(time):
        if time>pulse_width:
            return (A1*np.exp(-(time-pulse_width)/t1) + A2*np.exp(-(time-pulse_width)/t2))
        elif time<=pulse_width:
            return 1
    else:
        y = time.copy()
        y[time > pulse_width] = (A1*np.exp(-(time-pulse_width)/t1) + A2*np.exp(-(time-pulse_width)/t2))[time > pulse_width]
        y[time <= pulse_width] = 1
        
        if plot == True:
            plt.figure(dpi=300)
            plt.title('Release probability over time')
            plt.xlabel('Time (ms)')
            plt.ylabel('Release Probability (P_r = 1)')
            plt.plot(time, y)
            plt.show()
            
        return y
    
def compute_next_timestep(a1, a2, t0, pulse_width, max_dt, increment, plot = False, debug = False):
    
    n = 1
    min_dt = 200
    
    while True:
        try:
            t = np.linspace(t0, t0+min_dt*n, int((min_dt)/increment))
            z = a1 + a2* spike_train(t, pulse_width)
            result = integral(t, z)
            
            if plot == True:
                plt.plot(t, result, color = 'red')
                plt.show()
            
            x = np.random.uniform(0,1)
            tau = inverse(t-t0, result, -np.log(1-x))
            break
        
        except KeyboardInterrupt:
            print("Stopped by user")
            break
        
        except Exception as e:
            if debug:
                print(e)
                
            n += 1 
            
            if min_dt*n > max_dt:
                raise Exception('Max dt exceeded')
            
            else:
                if debug:
                    print(f"dt too small, new dt = {min_dt*n}")
                pass
    
    return tau

#Parameters

simlen = 50 #simulation length in ms
pulse_width = 1 #pulse width of AP stimulation in millseconds 
k = 0.004 #units of 1/vesicle*ms
R0 = 6 #total vesicles in RRP
async_thresh = 10 #ms after ap upon which releases are considered asynchronous
R_init = R0/2 #initial number of vesicles in RRP

P_r_list = [0.048, 0.44] #Probability of Release (per vesicle) values to iterate through
async_frac_list = [] #average async release fraction per P_r in P_r_list

plt.figure(dpi=600)
plt.rcParams.update({'font.size': 18}) #initialize a matplotlib figure

for P_r in P_r_list: #Choose a P_r from P_r_list
    times = [] #initialize a list containing times where a vesicle was released, aggregated across all iterations
    iteration = 0 #initialize number of iterations run so far
    
    while iteration < 30000: #sample at least 30000 times before stopping
        
        R = R_init #initialize RRP with R_init vesicles
        S = 0 #initialize with 0 vesicles released
        time = 0 #initialize current time in simulation as 0
        
        R_rxn = [1, -1] #if reaction 0, then RRP gains vesicle, if reaction 1, RRP loses vesicle
        S_rxn = [0, 1] #if reaction 0, no vesicles are released, if reaction 1, a vesicle is released
        
        while(time<simlen): #run the simulation as long as the current time is less than simlen
            a1 = k*(R0-R)
            a2 = P_r*R
        
            dt = compute_next_timestep(a1, a2, t0 = time, #compute when the first reaction happens
                                       pulse_width = pulse_width, 
                                       max_dt = 4000, increment = 1e-2)
            
            time += dt #move forward to when the reaction happens
            
            propensities = [a1, a2*spike_train(time, pulse_width)] #calculate propensities
            p_sum = np.sum(propensities) 
            propensities_prob = propensities/p_sum
            rxn = np.random.choice([0, 1], p = propensities_prob) #pick the reaction to run
            
            if rxn == 1 and time <= simlen: 
                times.append(time) #if a release event happens at this time, add it to the list of release events
            
            R = R + R_rxn[rxn] #update the number of vesicles in RRP
            S = S + S_rxn[rxn] #update the number of vesicles released
        
        iteration += 1
        if np.mod(iteration, 100) == 0:
            print(f'Iteration {iteration}') #output iteration number every 100 iterations
    
    times = np.array(times)#convert times to a numpy array
    
    def compute_async_frac(u_bound, times, async_thresh):
        #only compute the ratio within the simulation time interval
        data = times[times<=u_bound]
        
        syn = np.shape(data[data<=async_thresh])[0] #releases within async_thresh ms is synchronous
        asyn = np.shape(data[data>async_thresh])[0] #releases after async_thresh ms is asynchronous
        async_frac = asyn/(syn+asyn) #compute async release fraction
        
        plt.xlim(0,u_bound)
        bins = np.linspace(0, 50, 25)
        bin_centers = (bins[:-1]+bins[1:])/2
        plt.xlim(0,u_bound)
        counts, bins = np.histogram(data, bins = bins, density = True)  
        plt.plot(bin_centers, counts, '.', markersize = 15, label = f'P_r={P_r}')
        plt.plot(bin_centers, counts, '--', linewidth = 2, color = 'black') #plot the data but do not show yet; we will save everything at the end

        return async_frac
    
    async_frac = compute_async_frac(simlen, times, async_thresh)
    async_frac_list.append(async_frac)
    
plt.xlabel('Time (ms)')
plt.ylabel('Normalized Frequency')
plt.axvline(async_thresh, linestyle = '--', color = 'orangered')
plt.yscale('log')
plt.legend()
plt.savefig('/results/vesicle_releases_over_time.jpg')
#%%
plt.figure(dpi=300)
plt.scatter(np.array(P_r_list), async_frac_list)
plt.xlabel('Probability of release (per vesicle)')
plt.ylabel('Asynchronous release fraction')
plt.title('Async. Frac. vs. Prob. of release')
plt.savefig('/results/Async_frac_vs_P_r.jpg')
