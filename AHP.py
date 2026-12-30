import numpy as np
import sympy as sp

# fix the part when inconsistency happens with goal matrix
# mention what the problem is
# i need to be able to change top 2 criteria largest deviations
# explain where the problem might be? if the consistency_ratio doesn't change for all choices that implies i should change the criteria right? The option of choosing to chnage criteria weight or pairwise must happen here.
# in the correction it uses goal as something we must change which is wrong

def priority_vector(matrix):
    """
    Calculate the normalized principal right eigenvector of a matrix.

    Parameters
    ----------
    matrix : numpy.ndarray
        Square pairwise comparison matrix.

    Returns
    -------
    numpy.ndarray
        Real-valued normalized priority weights.
    """
    eigvals, eigvecs = np.linalg.eig(matrix)
    max_index = np.argmax(eigvals)
    max_eigvec = eigvecs[:, max_index]
    priority_vector = max_eigvec / np.sum(max_eigvec) #normalization
    return priority_vector.real

def consistency_ratio(matrix): #this works
    """
    Calculate the consistency ratio of a pairwise comparison matrix.

    The consistency ratio compares the matrix consistency index with
    a random-index value for matrices of the same size.

    Parameters
    ----------
    matrix : numpy.ndarray
        Square pairwise comparison matrix.

    Returns
    -------
    float
        Consistency ratio. A value below 0.1 is generally acceptable.
    """
    # Random Index values for matrices of size 1–10
    RI_dict = {1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
    eigvals, eigvecs = np.linalg.eig(matrix)
    max_eigval = np.max(eigvals).real   # largest eigenvalue
    n = np.trace(matrix)                # trace of matrix 
    CI = (max_eigval - n) / (n - 1)     # consistency index
    RI = RI_dict.get(n, 1.49)           # default RI if n > 10
    CR = CI / RI if RI != 0 else 0      # consistency ratio
    return CR
















def consistency_corrector(matrix, ev, labels=None):
    """
    Identify and interactively revise the least consistent comparison.

    The function compares upper-triangular entries using a deviation
    measure derived from the left and right eigenvectors. It prompts the
    user to replace the selected comparison until the consistency ratio
    is below 0.1.

    Parameters
    ----------
    matrix : numpy.ndarray
        Reciprocal pairwise comparison matrix.

    ev : numpy.ndarray
        Normalized right eigenvector (priority vector) for the matrix.

    labels : list[str], optional
        Names of the criteria/alternatives.

    Returns
    -------
    numpy.ndarray
        The corrected pairwise comparison matrix.
    """

    # Finding Left eigenvector (eigenvector of Aᵀ=v)
    eigvals, eigvecs = np.linalg.eig(matrix.T) 

    idx = np.argmax(eigvals.real) #finds the index where v is the eigenvector of Aᵀ corresponding to the largest eigenvalue
    left_ev = np.real_if_close(eigvecs[:, idx]) #v

    # Normalize left eigenvector
    left_ev = left_ev / np.sum(left_ev)
    #check dot product of left and right eigenvectors
    dot_product = np.dot(left_ev, ev)
    #make sure the dot product is close to 1

    n = matrix.shape[0]
    deviations = [] #check every element to see if there is a deviation from?

    # Compute deviation for each upper-triangular comparison
    for i in range(n):
        for j in range(i + 1, n):#condition that makes  to only check upper triangle
            deviation = left_ev[i] * ev[j] - (matrix[i, j] ** 2) * left_ev[j] * ev[j] #equation from perturbation theory
            deviations.append((deviation, i, j)) #add tuple to deviations list

    if not deviations: #in case there are no deviations found, we can return the original matrix
        print("No comparison pairs found.")
        return matrix

    # sort deviations by absolute value desceinding order to find the largest deviation
    deviations = sorted(deviations, key = lambda x: x[0], reverse = False)
    cr = consistency_ratio(matrix) #define cr
    while cr >= 0.1:
        #the goal is i want the user to choose if they want to change the top 2 deviations or just the largest deviation
        print(f"Current consistency ratio: {cr:.4f}. Please review one of the most inconsistent comparisons.")

        deviation, i, j = deviations[0]  # largest deviation

        left = labels[i] if labels else f"item {i+1}"
        right = labels[j] if labels else f"item {j+1}"

        print(
            f"Review comparison between '{left}' and '{right}' "
            f"(deviation = {deviation:.6f})"
        )

    
        preference = input(f'based on {_}, what is more important {left} or {right}? ') #check if the answer is exact
        while preference != left and preference != right:
            print('Incorrect input! \n Inputs are case sensitive so enter the exact options')
            preference = input(f'based on {_}, what is more important {left} or {right}? ')
        #Now we make the inputting of other options easy
        #here we're making the pairwise comparison of the criteria
        if preference == left:
            not_preference = right
        else:
            not_preference = left
            
        #make asking the question fit the above variables
        #rating of pereference
        comparison = float(input(f'in terms of {_} how much more important is {preference} to {not_preference} ? (Enter a value from 1 to 9): '))
        while type(comparison) != float or comparison < 1  or 9 < comparison:
            comparison = float(input(f"Error! Input numerical value (number) between [1,9] \n in terms of {_} how much more important is {preference} to {not_preference} ? (Enter a value from 1 to 9): "))
        if preference == left:
            matrix_element = comparison
        else:
            matrix_element =1/comparison
        matrix[i, j] = matrix_element
        matrix[j, i] = 1 / judgement_matrix[i, j]
        
        cr = consistency_ratio(matrix)
        print(f'consistency ratio is: {cr}')

    print("Consistency ratio is now acceptable.")

    return matrix

def og_consistency_corrector(matrix, ev):
    """
    Attempt the legacy consistency-correction workflow.

    This routine calculates deviations from the transposed-matrix
    eigenvector and identifies the pairwise entry with the largest
    deviation. It then prompts for a replacement value until the
    consistency ratio becomes acceptable.

    Parameters
    ----------
    matrix : numpy.ndarray
        Reciprocal pairwise comparison matrix.

    ev : numpy.ndarray
        Normalized right eigenvector (priority vector) for the matrix.

    Returns
    -------
    None
        This legacy routine updates the matrix interactively and does not
        explicitly return a value.
    """

    
    trans_matrix = np.transpose(matrix)
    trans_eigvals, trans_eigvecs = np.linalg.eig(trans_matrix)
    max_trans_eigval = np.max(trans_eigvals).real
    normlized_eigvec = max_trans_eigval*(1/(np.dot(max_trans_eigval,max_trans_eigval))**1/2)
    element_deviation = {}
    #assuming ev is normalized
    for i in range(len(matrix.shape[0])): #might be wrong [rows]
        for j in range(len(matrix.shape[0])) and j > i: #might be wrong [col]
            element_deviation[matrix[i][j]] = [normlized_eigvec[i] * ev[j] - (matrix[i][j]**2) * normlized_eigvec[j] * ev[j], i, j]

    #Now the index of the biggest value in list:
    for i in range(len(element_deviation)):
        idx = element_deviation.index(max(element_deviation.values[0]))

    #Now find the element responsible in matrix list: 
    matrix_element_position = element_deviation[idx][:1]
    print(f'comparison between a and b is what must be reviewed') #
    prev_element = matrix[matrix_element_position[0],matrix_element_position[0]]
    #updated_element
    element_update_valid = False

    
    while element_update_valid == False:
        matrix[matrix_element_position[0],matrix_element_position[0]] = input("update comparison? (Enter a number): ")
        updated_element = matrix[matrix_element_position[0],matrix_element_position[0]]

        #here we must check consistency ratio until we get what we want
        validity_check = consistency_ratio(matrix)
        if consistency_ratio(matrix)<0.1:
            element_update_valid = True
        else:
            element_update_valid = False

#############################################################################
#THIS IS WHERE YOU GET THE USER INPUT FOR THE NUMBER OF OPTIONS AND CRITERIA#
#############################################################################


num_criteria_set = False #set the 
while num_criteria_set == False: #criteria for the while loop to be satisfied
    num_criteria = input("How many criteria do you want to compare? (Enter a number): ") #ask user to enter to enter the number of criteria
    try:# try this block of code
        num_criteria = int(num_criteria) #declare num_criteria as in integer so we know the number of criteria
        if num_criteria < 2 or num_criteria > max_criteria: # this is to check if the number of criteria is valid. If its not valid we want to ask the user to input again
         num_criteria_set = False # the number of criteria is not valid if theres
         print(f"pick between 1 and {max_criteria}" ) # inform the user of the valid range of criteria
        else:
            num_criteria_set = True #if the input is valid then we can set the num_criteria_set to True so that we can exit the while loop
    
    except ValueError:  #if the input type is not an integer then this block of code is executed
        print("Error!! \ninput numerical value") #explain to the user that
        num_criteria_set = False
    
    ##List alternatives you want to compare?
    
    #make sure this process is repeated so it doesn't break
    
    #- let input be any data object (does it matter?)
    #- user need to provide contextual data for analysis to be
    # meaningful so if there's not data we need to ask user to input
    

num_options_set = False #set this to false so that we know when to turn off the while loop cause we want to set all the options
while num_options_set == False:  # condition for the while loop
    num_options = input("How many options do you want to compare? (Enter a number): ") #ask user for how many options they want to consider
    try: #try this block of code
        num_options = int(num_options) #declare num_options as in integer so we know the number of options
        if num_options < 2 or num_options > max_options:# this is to check if the number of options is valid. If its not valid we want to ask the user to input again
         num_options_set = False #the numebr of options is not valid if theres only 0, 1 or more than the max_options
         print(f"pick between 1 and {max_options}" ) #inform the user of the valid range of options
        else: #if the input is valid then we can set the num_options_set to True so that we can exit the while loop
            num_options_set = True
    
    except ValueError:  #if you dont add a number then this block of code is executed of you don't input an integer3 
        print("Error!! \n input numerical value") # this is to tell the user that the the input is not valid and they need to input a number
        num_options_set = False
    
##List alternatives you want to compare?

#make sure this process is repeated so it doesn't break

#- let input be any data object (does it matter?)
#- user need to provide contextual data for analysis to be
# meaningful so if there's not data we need to ask user to input

options = [] #list for the options names 
for i in range(num_options): #go through the number of options
    option = None #declare the option as None so that we can check if the user has inputted a value or not
    while option == None:#the condition for while loop to be satisfied
        option = input(f"Enter option {i+1}: ")#input the optiona name and store it in the option variable
    options.append(option) #add the option








def weights(criteria, num_criteria):  
    #On what criteria do you want to compare them?
    #make sure this process is repeated so it doesn't break
    
    criteria = ['goal'] #place holder
    criteria_matrix = {}
    
    for i in range(num_criteria): #loop through the number of criteria stated by user
        criterion = None #here we set the criterion to None so that we can name the criteria we want to add to criteria list
        while criterion == None: #the condition for while loop to be satisfied
            criterion = str(input(f"Enter criterion {i+1}: ") ) #input the criterion and store it as string
            criteria.append(criterion) #add the criterion to the criteria list
    
    #initialize the judgement matrices
    
    
            judgement_matrix = np.zeros((len(criteria)-1, len(criteria)-1))
            #we subtracting 1 so that we don't include goal criteria
    
    
            for i in range(0,len(criteria)-1): #Represents a row index so this is what the other elements are being compared to hence this is the numerator #the minus 1 is beacuse we already know one of the values in matrix
                for j in range(0,len(criteria)-1): #Represents a column index
                    if i == j:
                        judgement_matrix[i, j] = 1
                    elif i < j:
                        #find ways to improve this here so it doesn't break
                        
                        #make the reference object clear > 1 implies reference object is superior?
                        matrix_element_status = False #can make check more robust by checking if the value is a float and between 1 and 9
                        while matrix_element_status == False:
                            #choose what you feel is better
                            preference = input(f'based on goal, what is more important {criteria[i+1]} or {criteria[j+1]}? ') #
                            #check if the answer is exact
                            while preference != criteria[i+1] and preference != criteria[j+1]:
                                print('Incorrect input! \n Inputs are case sensitive so enter the exact options')
                                preference = input(f'based on goal, what is more important {criteria[i+1]} or {criteria[j+1]}? ')
                            #Now we make the inputting of other options easy
                            #here we're making the pairwise comparison of the criteria
                            if preference == criteria[i+1]:
                                not_preference = criteria[j+1]
                            else:
                                not_preference = criteria[i+1]
                                
                            #make asking the question fit the above variables
                            #rating of pereference
                            #fix this so that it doesn't break when user inputs a non numerical value
                            while True:
                                try:
                                    comparison = float(input(f'in terms of goal how much more important is {preference} to {not_preference} ? (Enter a value from 1 to 9): '))
                                    if 1 <= comparison <= 9:
                                        break
                                    else:
                                        print("Error! Input numerical value (number) between [1,9]")
                                except ValueError:
                                    print("Error! Input numerical value (number) between [1,9]")
            
                            if preference == criteria[i+1]:
                                matrix_element = comparison
                            else:
                                matrix_element =1/comparison
    
                            judgement_matrix[i, j] = matrix_element
                            judgement_matrix[j, i] = 1 / judgement_matrix[i, j]
                            matrix_element_status = True
            pv = priority_vector(judgement_matrix)
            cr = consistency_ratio(judgement_matrix)
            if cr > 0.1:
                print(f'inconsistency detected in {_} matrix ')
                consistency_corrector(judgement_matrix, pv, labels=criteria[1:]) #problem is this starts with goal and we don't care for that when we finding values to change.
            print(pv) #weights we want to use
    return pv, cr, judgement_matrix, criteria
        """
        else:
            comacomparison()
        """
#scale needs to in dictionary format with meaning attached
scale = [i for i in range(1,10)]



max_options = 5
max_criteria = 5
def comparison(options, criteria, criteria_matrix): #here you must remove the goal in the  criteria loop
    for _ in criteria : #give this underscore a more descriptive name because it helps with debugging and readability of code
            #create judgement matrix for goal because the dimensions are defined differently to the options
            #jugdement matrix
        
            if _ != 'goal': 
    
    judgement_matrix = np.zeros((len(options), len(options))) #create judgement matrix for criteria because the dimensions are defined differently to the options
    
    
    for i in range(len(options)): #this must represent the row index because this is what the other elements are being compared to hence this is the numerator
        for j in range(len(options)):
            if i == j: #condition for the diagonals
                judgement_matrix[i, j] = 1 #entry for the daiagonals
            elif i < j+1: #this is for the upper triangle of matrix
                #make sure this process is repeated so it doesn't break
                matrix_element_status = False #make this more robust by checking if the value is a float and between 1 and 9
                while matrix_element_status == False: #condition to continue while loop
                    #choose what you feel is better
                    ###
                    #the _ to make this work isnt here
                    ###

                    preference = input(f'based on {_}, what is more important {options[i]} or {options[j]}? ') #for this criteria whats more important
                    #check if the answer is exact
                    while preference != options[i] and preference != options[j]:
                        print('Incorrect input! \n Inputs are case sensitive so enter the exact options')
                        preference = input(f'based on {_}, what is more important {options[i]} or {options[j]}? ')
                    #Now we make the inputting of other options easy
                    #now the options are being compared based on the criteria
                    if preference == options[i]:
                        not_preference = options[j]
                    else:
                         not_preference = options[i]
                        
                    #make asking the question fit the above variables
                    comparison = float(input(f'in terms of {_} how much more important is {preference} to {not_preference} ? (Enter a value from 1 to 9): '))
                    while type(comparison) != float or 1 > comparison or comparison > 9:
                        comparison = float(input(f"Error! Input numerical value (number) \n in terms of {_} how much more important is {preference} to {not_preference} ? (Enter a value from 1 to 9): "))
                    #below we entering the comparison value into matrix
                    if preference == options[i]: #we must be going along row wise so the first option so optionp[i] must be the value that signals row. In the criteria one we had to account for goal being the forst element in list
                        #if we prefer option[i] to option[j] then the value of the comparison is entered into the matrix as is because it is the numerator
                        matrix_element = comparison
                    else:
                        #if we prefer option[j] to option[i] then the value of the comparison is entered into the matrix as 1/comparison because it is the denominator
                        matrix_element =1/comparison
                    try: #this block enters the values into the matrix
                        #this block is to catch the error when the user inputs a non numerical value
                        #this block needs improvement somehow
                        matrix_element = float(matrix_element) #it breaks here
                        #
                        if 1 <= matrix_element <= 9 or 1/9 <= matrix_element <= 1/2:
                            judgement_matrix[i, j] = matrix_element
                            judgement_matrix[j, i] = 1 / judgement_matrix[i, j]
                            matrix_element_status = True
            
                    except ValueError:  #will this work if i dont add a number?
                        print("Error!! \n input numerical value")
                        matrix_element_status = False
                            
    
                
        pv = priority_vector(judgement_matrix)
        cr = consistency_ratio(judgement_matrix)
        if cr > 0.1:
            print(f'inconsistency detected in {_} matrix ')
            consistency_corrector(judgement_matrix, pv, labels=options)                

    criteria_matrix[_] = [judgement_matrix, pv, cr]
    
                      
    


##How many alternatives do you want to compare?

#make sure this process is repeated so it doesn't break

#- the goal here is to prevent the app from breaking when a user inputs the number of options that want they want to compare.

#-we need to make sure that input is an integer, if its not an integer we want the user to try inputing again

#-if user inputs zero then the caluclations won't work so force user to input real data

#here you must turn it into a function.

       
#turn the else part into a function so that it can be called for each criterion
    
        
#Now we can calculate the priority vector and consistence ratio for each criterion and the overall priority vector
#for _ in criteria_matrix.keys():
#    pv = priority_vector(criteria_matrix[_])
#    cr = consistency_ratio(criteria_matrix[_])
#    criteria_matrix[_] = [criteria_matrix[_], pv, cr]
#    if cr > 0.1:
#        print(f'inconsistency detected in {_} matrix ')

#print(criteria_matrix)

final_pv = []

for i in range(len(options)):
    row_vector = []
    for crit in criteria_matrix:
        if crit != 'goal':
            # collect option i's priority under each criterion
            row_vector.append(criteria_matrix[crit][1][i])
    # convert to NumPy array for dot product
    row_vector = np.array(row_vector)
    # dot product with normalized goal weights
    final_pv.append(np.dot(criteria_matrix['goal'][1], row_vector))

final_pv = np.array(final_pv)

# improve interpretation and output of final data
print(final_pv)


#Structure of AHP is there now your goal is to refine what you've done
#does the goal matrix need a consistency check? No






