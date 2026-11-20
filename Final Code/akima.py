import numpy as np
import matplotlib.pyplot as plt

def akima(x, y, xr):

    n = len(x)

    # Initializing Slope Arrays
    m = np.zeros(n-1)
    s = np.zeros(n)

    # Initializing Polynomial Coefficient Arrays
    a = np.zeros(n-1)
    b = np.zeros(n-1)
    c = np.zeros(n-1)
    d = np.zeros(n-1)

    # Generating Linear Slopes
    for i in range(n-1):
        m[i] = (y[i+1]-y[i])/(x[i+1]-x[i])

    # Extending Slopes for Boundary Behavior
    me = np.zeros(n+3)
    me[2:n+1] = m

    me[1] = 2*me[2]-me[3]
    me[0] = 2*me[1]-me[2]

    me[n+1] = 2*me[n]-me[n-1]
    me[n+2] = 2*me[n+1]-me[n]

    # Generating Estimated Derivatives
    for i in range(n):

        w1 = abs(me[i+3]-me[i+2])
        w2 = abs(me[i+1]-me[i])

        if w1+w2 == 0:
            s[i] = (me[i+1]+me[i+2])/2
        else:
            s[i] = (w1*me[i+1]+w2*me[i+2])/(w1+w2)

    # Generating Akima Polynomial Coefficients
    for i in range(n-1):

        a[i] = y[i]
        b[i] = s[i]

        c[i] = (3*m[i]-2*s[i]-s[i+1])/(x[i+1]-x[i])
        d[i] = (s[i]+s[i+1]-2*m[i])/(x[i+1]-x[i])**2

    # Evaluating Akima Polynomial
    P = np.zeros(len(xr))

    for j in range(len(xr)):

        i = np.searchsorted(x, xr[j], side='right')-1
        i = np.clip(i, 0, n-2)

        dx = xr[j]-x[i]

        P[j] = a[i]+b[i]*dx+c[i]*dx**2+d[i]*dx**3

    return P
