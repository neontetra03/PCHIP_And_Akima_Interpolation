from matplotlib.markers import MarkerStyle
import math
import numpy as np
import matplotlib.pyplot as plt

#________________________________________
def provide_information( func ):
    def augment_function():
        print("This is the PCHIP Interpolation program")
        print("It will calculate a monotonic cubic spline and evaluate a requested point.")

        value = func()

        print("Thank you for using PCHIP Interpolation")
        return( value )
    return augment_function
#________________________________________
#________________________________________
@provide_information
#________________________________________
def main():
    global exact_data, interp, hermite, my_plot
    #________________________________________
    # Activate objects according to class
    exact_data = Partition()
    interp     = PCHIP_Interpolation( exact_data )
    hermite    = Hermite_Function( exact_data, interp )
    my_input   = Input_Management( exact_data )
    my_plot    = Plot( exact_data, hermite )
    #________________________________________
    # Call Functions

    x_new = my_input.prompt_the_user() # Receive input from user, validate the input and locate the sub-interval

    value = hermite.evaluate_spline_at_point(x_new, interp ) # Evaluate the Spline and Display the output

    my_plot.plotter( x_new, value )
    return( value )
    #________________________________________
#________________________________________
def interpolate_at(x_new):
    data = Partition()
    interp = PCHIP_Interpolation(data)
    hermite = Hermite_Function(data, interp)
    return hermite.evaluate_spline_at_point(x_new, interp)
#________________________________________
class Partition(object): # return y as the interpolated value of the function at the interpolation point
    #________________________________________
    def __init__( self ):
        # print(f"I am in init of PCHIP_Interpolation class")
        self.I = [0,2,3,5,6,8,9,11,12,14,15] #TODO move this out
        self.F = [10,10,10,10,10,10,10.5,15,50,60,85]
        self.n = len(self.I)

        # print(f"Interpolation between points in range I")
        # print(f"I = {self.I}")

        self.define_subintervals()

        return
    #________________________________________
    def define_subintervals( self ):
        # print(f"I am in init of PCHIP_Interpolation class")

        I = self.I
        F = self.F
        n = self.n

        rows    = 2
        columns = n

        self.subintervals = []

        for i in range(n-1):
            a = I[i]
            b = I[i+1]
            self.subintervals.append([a, b ])

        return
#________________________________________
class PCHIP_Interpolation: # return y as the interpolated value of the function at the interpolation point
    #________________________________________
    def __init__( self, exact_data ):
        # print(f"I am in init of PCHIP_Interpolation class")
        self.I = exact_data.I
        self.F = exact_data.F
        self.n = exact_data.n

        self.initialize_derivatives()
        self.monotonocity_set()

        return
    #________________________________________
    #________________________________________
    def initialize_derivatives(self):
        n = self.n
        F = self.F
        I = self.I

        # print(f"initializing derivatives")

        # for i in range(n-1):

        # STEP 2 Initialize derivative

        self.h = [ I[i+1] - I[i] for i in range(n-1) ] # h: length of interpolation sub-interval [a,b]
        h = self.h
        self.delta = [ (F[i+1] - F[i])/h[i] for i in range(n-1)]
        delta = self.delta
        self.d = [0.0] * n  # list the size of n
        d = self.d

        if n > 2: #interior point
            d[0] = ( delta[ 0 ] * h[1] + delta[1] * h[0] ) / ( h[0] + h[1] )
            # current derivative is
            # (slope * length of next interval plus next slope * length of current interval)
            # / (sum of length of current and next intervals)

            for i in range(1, n-1 ): # avoiding first and last points
                d[i] = (delta[i-1] * h[i]+ delta[i] * h[i-1]) / (h[i-1]+h[i])
            d[-1] = ( delta[-2] * h[-1] + delta[-1] * h[-2] ) / (h[-2] + h[-1] )

        elif n == 2:
            d = [ delta[0] , delta[0] ] # TODO explain smoothing
            # print(f"derivative is {d}")


        self.h = h
        self.d = d
        self.delta = delta

        return
    #________________________________________
    #________________________________________
    def monotonocity_set(self):# STEP 3 apply monotonocity set conditions to restrict the tangent vector to radius 3

        n     = self.n
        F     = self.F
        I     = self.I
        delta = self.delta
        d     = self.d

        # for i in range(n-1):
        for k in range(n-1):
            if delta[k] == 0:
                d[k]     = 0.0
                d[k+1]   = 0.0
                continue

            alpha = d[k]/delta[k]
            beta  = d[k+1]/delta[k]

            if alpha   < 0: #smooth slope to 0
                d[k]   = 0.0
                alpha  = 0.0
            if beta    < 0:
                d[k+1] = 0.0
                beta   = 0.0

            magnitude = alpha**2 + beta**2 #tangent slope magnitude
            if magnitude > 9: #TODO explain
                tau = 3.0/ np.sqrt(magnitude) #TODO explain
                d[k] = tau * alpha * delta[k]
                d[k+1] = tau * beta * delta[k]
        return
    #________________________________________
#________________________________________
#________________________________________
class Hermite_Function:

    #________________________________________
    def __init__( self, exact_data, interp ):
        # print(f"I am in init of PCHIP_Interpolation class")
        self.I = exact_data.I
        self.F = exact_data.F
        self.n = exact_data.n
        self.subintervals = exact_data.subintervals

        self.h = interp.h
        self.d = interp.d

        self.generate_PCHIP_curve()

        return
    #________________________________________
    #________________________________________
    def generate_PCHIP_curve( self ):

        # print(f"generating dense plot of points for interpolation curve")

        I = self.I
        F = self.F
        n = self.n
        subintervals = self.subintervals

        h = self.h
        d = self.d

        self.spline = []

        for sub in subintervals:
            a = sub[0]
            b = sub[1]
            k = I.index(a) # TODO explain

            self.dense_x = np.linspace(a,b,50)

            t = (self.dense_x - a)/(h[k])
            t2 = t**2
            t3 = t**3

            #hermite basis functions
            h00 = 2 * t3 - 3 * t2 +1
            h10 = t3 - 2 * t2 + t
            h01 = -2 * t3 + 3 * t2
            h11 = t3 - t2

            self.dense_y = h00 * F[k] + h10 * h[k] * d[k] + h01 * F[k+1] + h11 * h[k] * d[k+1]

            self.spline.append([self.dense_x, self.dense_y])
        # display(self.spline)
        return
    #________________________________________
    #________________________________________
    def evaluate_spline_at_point(self, x_new, interp ):

        self.h = interp.h
        self.d = interp.d

        # print(f"evaluating cubic spline")

        I = self.I
        F = self.F

        h = self.h
        d = self.d

        # y = []
        k = 0

        while I[k+1] < x_new:
            k += 1

        t = (x_new - I[k])/(h[k])
        t2 = t**2
        t3 = t**3

        #hermite basis functions
        h00 = 2 * t3 - 3 * t2 +1
        h10 = t3 - 2 * t2 + t
        h01 = -2 * t3 + 3 * t2
        h11 = t3 - t2

        value = float(h00 * F[k] + h10 * h[k] * d[k] + h01 * F[k+1] + h11 * h[k] * d[k+1])
        # y_value.append(value)
        print(f"interpolated y({x_new}) = {value}")

        return( value )
    #________________________________________

#________________________________________
#________________________________________
class Input_Management:
    #________________________________________
    def __init__( self, exact_data ):
        # print(f"I am in init of PCHIP_Interpolation class")
        self.I = exact_data.I
        self.F = exact_data.F
        self.n = exact_data.n

        self.subintervals = exact_data.subintervals

        return
    #________________________________________
    #________________________________________
    def prompt_the_user(self):

        while True:
            try:
                x_new = float(input(f"Enter a value of x to interpolate between points in I: {self.I} : " ))
            except ValueError:
                print()
                continue

            if self.check_value( x_new ) is not False:
                self.x_new = x_new
                break

        return( self.x_new )
    #________________________________________
    #________________________________________
    def check_value(self, x_new): # STEP 1: check if the new point is valid
        # print(f"I will now check values")
        n = self.n
        F = self.F
        I = self.I

        for i in range(n-1):
            # define variables
            # I is given data as an array
            # f is the exact value of the function for each exact data point in I
            # x_new is the given interpolation point between exact points

            if x_new < I[0]:
                print(f"x = {x_new} is out of range")
                print(f"please enter a value between {I[0]} and {I[-1]}")
                return ( False, False ) # Returns False so the main loop knows to ask again

            elif x_new > I[-1]:
                print(f"x = {x_new} is out of range")
                print(f"please enter a value between {I[0]} and {I[-1]}")
                return ( False, False )

            elif x_new == I[i]:
                print(f"an exact value of x already exists at x = {x_new}")
                print("please enter a value for x between the points in I ")
                return ( False, False )

            elif I[i] < x_new < I[i+1]:
                for sub in self.subintervals:
                    x_new_a = sub[0]
                    x_new_b = sub[1]

                    if x_new_a < x_new < x_new_b:
                        self.x_new_a = sub[0]
                        self.x_new_b = sub[1]

                        print(f"given Interpolation Point: x = {x_new}")
                        print(f"Interpolation Sub-interval:")
                        print(f"     a <  x  < b")
                        print(f"{self.x_new_a:6.0f} < {x_new} < {self.x_new_b}")
                        return(True, True)

#________________________________________
#________________________________________
class Plot:

    #________________________________________
    def __init__( self, exact_data, hermite ):
        # print(f"plotting interpolation")

        self.I = exact_data.I
        self.F = exact_data.F
        self.n = exact_data.n

        self.spline = hermite.spline

        return
    #________________________________________
    #________________________________________
    def plotter( self, x_new, value ):

        fig, ax = plt.subplots(figsize=(8,4.5))
        for x,y in self.spline:
            ax.plot(x,y, zorder=1)

        ax.scatter(self.I, self.F, c = "k", s = 10, label = "Exact Data")
        if x_new not in self.I:
            ax.plot(x_new, value, "*", c = "black", markersize = 15, label = "Interpolant")
            plt.annotate(f"({x_new}, {value:.4})", xy=(x_new,value), xytext=(10,10), textcoords="offset points", ha="right",va="bottom")
        ax.legend()
        ax.set_xticks(np.arange(int(np.min(self.I)), int(np.max(self.I)+1)))
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$p(x)$")
        ax.set_title("PCHIP Interpolation",fontfamily="serif", fontweight="bold", pad=10)
        plt.show()

        return
    #________________________________________
    #________________________________________
#________________________________________
#________________________________________
if __name__ == "__main__":
    main()