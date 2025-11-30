import numpy as np
from mysklearn.mypytable import MyPyTable 
import mysklearn.myevaluation as eval

def dataset_deep_copy(table):
    """ copies a mypytable object for editing, so if certain rows are deleted (if program deletes rows with NA), the original object
        is still available that contains the NA values
    
    Parameters: 
        table (mypytable object): an object from the mypytable class, used to copy from

    Returns:
        object: a mypytable object that is a deep copy of another mypytable object passed into the method

    """
    copied_col_names = []
    copied_data = []

    
    for item in table.column_names:
        copied_col_names.append(item)
    
    for row in table.data:
        copied_data.append(row)

    new_dataset = MyPyTable(copied_col_names, copied_data)

    return new_dataset


def get_frequency(column):
    """creates a dictionary for the frequency of each unique value in a list
    
    Parameters:
        column (list): a list that contains any values, so this method can find the frequency  of each unique value in the list

    Returns:
        dictionary: a dictionary that has each unique value in the column parameter as a key, and the number of times the unique value appears in the 
                    column paramater list

    """    
    freq = {}

    for value in column:
        if value in freq:
            freq[value] += 1
        else:
            freq[value] = 1

    return freq


def my_discretizer(y_val):
    """returns the classification for a given value, this function is typically used for testing

    Parameters:
        y_val (int): an integer that is used to be converted to a categorical value

    Returns:
        string: a string that represents a continuous value as a categorical attribute
    
    """

    if y_val >= 100:
        return "high"
    
    return "low"
    

def distance(x_train, x_test):
    """calculates the euclidean distance formula for kNN classifier

    Parameters:
        x_train (list of int): a list of x-values, representing the predicted points on a graph
        x_test (list of int): a list of x-values, representing the "actual" points on a graph

    Returns:
        int: the distance between all points from x_train to x_test

    """

    return (sum((x_train[x] - x_test[x])** 2 for x in range(len(x_train))))**0.5


def calculate_doe_ratings(mpg):
    """classifies the mpg values to be a rating from the DOE (continuous attribute becomes categorical)
    
    Parameters:
        mpg (int): a value from the mpg column that is converted to a rating per the DOE 

    Returns:
        int: a integer that represents a rating from the DOE that corresponds to the given mpg value
    """

    if mpg >= 45:
        rating = 10
    elif mpg >= 37:
        rating = 9
    elif mpg >= 31:
        rating = 8
    elif mpg >= 27:
        rating = 7
    elif mpg >= 24:
        rating = 6
    elif mpg >= 20:
        rating = 5
    elif mpg >= 17:
        rating = 4
    elif mpg >= 15:
        rating = 3
    elif mpg >= 14:
        rating = 2
    else:
        rating = 1

    return rating

def random_subsample(iterations, x_data, y_data, size = 0.33, state = None, shuffle = False):
    """ iteratively calls the train_test_split function, extracting multiple training and testing datasets for each iteration
    
    Parameters:
        iterations (int): number of times the train_test_split function is called
        x_data (list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        y_data (list of obj): The target y values (parallel to x_data)
            The shape of y is n_samples
        size (float or int): float for proportion of dataset to be in test set or int for absolute number of instances to be in test set
        state (int): integer used for seeding a random number generator for reproducible results
        shuffle (bool): whether or not to randomize the order of the instances before splitting

    Returns:
        X_train_list (list of list of list of obj): the lists of all the x-train data lists for each iteration
        X_test_list (list of list of list of obj): the lists of all the x-test data lists for each iteration
        y_train_list (list of list of obj): the lists of all the y-train data parallel to the X_train_list
        y_test_list (list of list of obj): the list of all the y-test data (actual values) parallel to the X_test_list
        
    """

    # create multiple lists, as each list will contain lists for each iteration, containing the list of values for X or y
    X_train_list = []
    X_test_list = []
    y_train_list = []
    y_test_list = []

    for _ in range(iterations): # iteratively calls the train_test_split function
        X_train, X_test, y_train, y_test = eval.train_test_split(x_data, y_data, size, state, shuffle)
        
        # saves all the results of each iteration
        X_train_list.append(X_train) 
        X_test_list.append(X_test)
        y_train_list.append(y_train)
        y_test_list.append(y_test)

    return X_train_list, X_test_list, y_train_list, y_test_list

def cross_val_predict(x_data, n_splits = 5, state = None, shuffle = False):
    """ calls the kfold_split function with a certain number of splits
    
    Parameters:
        x_data (list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        n_splits (int): number of subsets the x_data is partitioned into
        state (int): integer used for seeding a random number generator for reproducible results
        shuffle (bool): whether or not to randomize the order of the instances before splitting

    Returns:
        List of 2 item tuples: list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold
        
    """

    # since kfold_split is function that already iterates depending on the number of splits, no need to iterate in this function
    return eval.kfold_split(x_data, n_splits, state, shuffle) 
    
def bootstrap_method(iterations, x_data, y_data = None, n_samples = None, state = None):
    """ iteratively calls the bootstrap function, extracting multiple training and testing datasets for each iteration
    
    Parameters:
        iterations (int): number of times the bootstrap function is called
        x_data (list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
            Defaulted to None, as only the x-data is used in the boostrap method
        n_samples (int):  Number of samples to generate. If left to None (default) this is automatically
            set to the first dimension of x_data.
        state (int): integer used for seeding a random number generator for reproducible results

    Returns:
        X_train_list (list of list of list of obj): the lists of all the x-train data lists for each iteration
        X_OOB_list (list of list of list of obj): the lists of all the x-test data lists for each iteration (x_data not selected used as testing set)
        y_train_list (list of list of obj): the lists of all the y-train data parallel to the X_train_list
        y_OOB_list (list of list of obj): the list of all the y-test data (actual values) parallel to the X_OOB_list (actual values for the X_OOB_list testing dataset)
    """
    
    # create multiple lists, as each list will contain lists for each iteration, containing the list of values for X or y
    X_sample_list = []
    X_OOB_list = []
    y_sample_list = []
    y_OOB_list = []

    for _ in range(iterations): # iteratively calls the bootstrap function
        X_sample, X_out_of_bag, y_sample, y_out_of_bag = eval.bootstrap_sample(x_data, y_data, n_samples, state)
        
        # saves all the results of each iteration
        X_sample_list.append(X_sample)
        X_OOB_list.append(X_out_of_bag)
        y_sample_list.append(y_sample)
        y_OOB_list.append(y_out_of_bag)

    return X_sample_list, X_OOB_list, y_sample_list, y_OOB_list
    
def calculate_entropy(x_attribute, y_data):
    """calculates the entropy of an attribute
    
    Parameters:
        x_attribute(list of objects): the values of a column/partition of an attribute
        y_data(list of objects): the values of the class label for the attribute/partition, used to calculate the entropy

    Returns:
        e_new (float): the entropy of a specific column/partition
        
    """
    
    freq = get_frequency(y_data) # finds the number of times an attribute appears in dataset
    
    e_new = 0
    x_freq = get_frequency(x_attribute)
    for value in x_freq.keys():
        e_curr = 0
        for key in freq.keys():
            count = 0
            for index, val in enumerate(x_attribute):
                if (val == value and y_data[index] == key):
                    count += 1 # finds the numerator when calculating entropy

            if count == 0:
                e_curr += 0 # in case there are no instances, e_curr needs to be set to 0 or else there is an error with log2
            else:
                e_curr += ((-count/x_freq[value]) * (np.log2(count/x_freq[value])))
            
        e_new += (x_freq[value]/len(y_data)) * e_curr # multiplies entropy of each value of an attribute to a value across the dataset
    
    return float(e_new)

def attribute_to_split(X_data, y_data, curr_attr):
    """finds the attribute with the lowest entropy to split on 
    
    Parameters:
        X_data(list of list of object): the X_data (of a partition) to find the attribute with the lowest entropy
        y_data (list of object): the class labels (of a partition)
        curr_attr (list of int): the indices of the remaining atributes being considered for partitioning 

    Returns:
        all_entropy.index(min(all_entropy)) (index): the position of the attribute with the smallest entropy
        
    """

    all_entropy = []

    for col in range(len(X_data[0])): # calculates the entropies of all the attributes
        curr_col = []
        for row in X_data:
            curr_col.append(row[col])
        
        all_entropy.append(calculate_entropy(curr_col, y_data))

    for index in range(len(all_entropy)):
        if index not in curr_attr: 
            all_entropy[index] = 10 # sets the entropy of an already picked attribute to 10, so it does not get picked 

    return all_entropy.index(min(all_entropy))

def all_same_values(y_data):
    """checks to see if all the class labels are the same (so a leaf node can be created)
    
    Parameters:
        y_data (list of objects): the class labels of a partition

    Returns:
        bool: returns True if all class labels are the same
        
    """
    first_val = y_data[0] # checks to see if all values are the same as the first value
    for y in y_data:
        if y != first_val:
            return False
    return True

def partition_data(X_data, y_data, att_to_split):
    """splits data based on attribute values
    
    Parameters:
        X_data (list of list of objects): the X-values of the data to split up based on an attribute value
        y_data (list of objects): the y-values/class labels of the data to split up, to parallel the split of X_data
        att_to_split (int): the index of the attribute with the lowest entropy to partition the data

    Returns:
        subset (dict contining lists of objects): the partitioned X and y data, with the 0 index of the list in the
            dictionary being the X values and the 1 index being the y values
            shape: {attribute_val1: [[x, x, x], [y]]}
        
    """
    subset = {}

    for index, row in enumerate(X_data):
        value = row[att_to_split] # splits data up based on the attribute with the lowest entropy
        if row[att_to_split] not in subset:
            subset[row[att_to_split]] = ([],[]) # adds a blank when there is no instance corresponding to an attribute value 
        subset[value][0].append(row)
        subset[value][1].append(y_data[index])
    
    subset_items = sorted(subset.items()) # sorts alphabetically
    subset = dict(subset_items)

    return subset

def get_col(X_data, col_num):
    """returns a column of a dataset
    
    Parameters:
        X_data (a list of a list of objects): the list of training samples
        col_num (integer): the column index of the column being returned

    Returns:
        return_col (list of objects): all values in a specific column
        
    """
    
    return_col = []
    for row in X_data:
        return_col.append(row[col_num])
    
    return return_col