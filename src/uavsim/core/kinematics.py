"""Original uavlab first-order velocity dynamics, shared by single and multi-UAV worlds.

This is a kinematic screening model, not motor/attitude/aerodynamic simulation.
"""
import math
import numpy as np


def integrate_fleet(position, velocity, target_velocity, dt, tau, max_speed):
    """Vectorized position/velocity part of integrate; same first-order model."""
    target = np.asarray(target_velocity,dtype=float)
    speed = np.linalg.norm(target,axis=1,keepdims=True)
    target = target*np.minimum(1.,max_speed/np.maximum(speed,1e-12))
    new_velocity = np.asarray(velocity)+(target-np.asarray(velocity))*min(1.,dt/max(tau,1e-3))
    return np.asarray(position)+new_velocity*dt,new_velocity

def integrate(position,velocity,yaw,target_velocity,yaw_rate,dt,tau,max_speed,wind=None):
    target=np.asarray(target_velocity,dtype=float)
    speed=float(np.linalg.norm(target))
    if speed>max_speed:target=target*max_speed/speed
    new_velocity=np.asarray(velocity)+(target-np.asarray(velocity))*min(1.,dt/max(tau,1e-3))
    new_position=np.asarray(position)+(new_velocity+(np.zeros(3) if wind is None else wind))*dt
    new_yaw=math.atan2(math.sin(yaw+yaw_rate*dt),math.cos(yaw+yaw_rate*dt))
    return new_position,new_velocity,new_yaw
