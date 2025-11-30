import numpy as np # use numpy's random number generation
from mysklearn import myutils

def train_test_split(X, y, test_size=0.33, random_state=None, shuffle=True):
    """Split dataset into train and test sets based on a test set size.

    Args:
        X(list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X)
            The shape of y is n_samples
        test_size(float or int): float for proportion of dataset to be in test set (e.g. 0.33 for a 2:1 split)
            or int for absolute number of instances to be in test set (e.g. 5 for 5 instances in test set)
        random_state(int): integer used for seeding a random number generator for reproducible results
            Use random_state to seed your random number generator
                you can use the math module or use numpy for your generator
                choose one and consistently use that generator throughout your code
        shuffle(bool): whether or not to randomize the order of the instances before splitting
            Shuffle the rows in X and y before splitting and be sure to maintain the parallel order of X and y!!

    Returns:
        X_train(list of list of obj): The list of training samples
        X_test(list of list of obj): The list of testing samples
        y_train(list of obj): The list of target y values for training (parallel to X_train)
        y_test(list of obj): The list of target y values for testing (parallel to X_test)

    Note:
        Loosely based on sklearn's train_test_split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
    """
    np.random.seed(random_state)

    X_copy = X[:] # copy all X and y values to shuffle if needed
    y_copy = y[:]

    X_train = []
    y_train = []

    for i in range(len(X_copy)): # saves each row into the training set
        if shuffle: # if shuffle is True, a random row from the list of samples is saved repeatedly until there are no more rows left
            rand_int = np.random.randint(0, len(X_copy))
            X_train.append(X_copy.pop(rand_int)) # need to pop so the same row isn't randomly chosen twice (why a copy of X was created)
            y_train.append(y_copy.pop(rand_int))
        else:
            X_train.append(X_copy[i])
            y_train.append(y_copy[i])

    if type(test_size) is float: # if a proportion is given for the division of the dataset, instead of just the number of rows
        num_of_rows = test_size * len(X_train)
        if (num_of_rows - int(num_of_rows)) > 0: # in case the proportion of a dataset is not a whole number, the number of rows will be rounded up
            num_of_rows = int(num_of_rows) + 1
        else:
            num_of_rows = int(num_of_rows)
    else:
        num_of_rows = test_size 

    X_test = []
    y_test = []

    # starts towards the end of dataset - number of rows used for testing, since after each row is popped, the rows after shift up
    # ensures the last number of rows are saved and deleted from training set
    test_index_start = len(X_train) - num_of_rows 

    for _ in range(num_of_rows):
        X_test.append(X_train.pop(test_index_start))
        y_test.append(y_train.pop(test_index_start))

    return X_train, X_test, y_train, y_test

def kfold_split(X, n_splits=5, random_state=None, shuffle=False):
    """Split dataset into cross validation folds.

    Args:
        X(list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        n_splits(int): Number of folds.
        random_state(int): integer used for seeding a random number generator for reproducible results
        shuffle(bool): whether or not to randomize the order of the instances before creating folds

    Returns:
        folds(list of 2-item tuples): The list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold

    Notes:
        The first n_samples % n_splits folds have size n_samples // n_splits + 1,
            other folds have size n_samples // n_splits, where n_samples is the number of samples
            (e.g. 11 samples and 4 splits, the sizes of the 4 folds are 3, 3, 3, 2 samples)
        Loosely based on sklearn's KFold split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html
    """
    np.random.seed(random_state)

    # to divide up the folds, to see which indexes are used for training or testing
    x_length = len(X)
    x_unshuffled_indices = list(range(x_length))
    
    X_copy = X[:]
    X_train = []
    X_indices = []

    for i in range(len(X_copy)): # saves each row into the training set
        if shuffle: # if shuffle is True, a random row from the list of samples is saved repeatedly until there are no more rows left
            rand_int = np.random.randint(0, len(X_copy))
            X_train.append(X_copy.pop(rand_int)) # need to pop so the same row isn't randomly chosen twice (why a copy of X was created)
            X_indices.append(x_unshuffled_indices.pop(rand_int))
        else:
            X_train.append(X_copy[i])
            X_indices.append(x_unshuffled_indices[i])

    # divides the indexes into folds, in case the folds do not partition dataset evenly
    # ensures the last few folds have a lower number of indices, if dataset not divided evenly
    fold_sizes = [x_length // n_splits + (1 if i < x_length % n_splits else 0)
                  for i in range(n_splits)]

    # saves indexes for the folds, divided into tuples depending on training and testing
    folds = []
    curr = 0
    for size in fold_sizes:
        start, stop = curr, curr + size # saves the start and stop indices for the X_indices for testing
        test_index = X_indices[start:stop]
        train_index = X_indices[0:start] + X_indices[stop:] # saves the data before and after the testing data, used as training data
        folds.append((train_index, test_index))
        curr = stop # moves up the dataset, so only the start and stop indicies for testing data is looked at

    return folds

# BONUS function
def stratified_kfold_split(X, y, n_splits=5, random_state=None, shuffle=False):
    """Split dataset into stratified cross validation folds.

    Args:
        X(list of list of obj): The list of instances (samples).
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X).
            The shape of y is n_samples
        n_splits(int): Number of folds.
        random_state(int): integer used for seeding a random number generator for reproducible results
        shuffle(bool): whether or not to randomize the order of the instances before creating folds

    Returns:
        folds(list of 2-item tuples): The list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold

    Notes:
        Loosely based on sklearn's StratifiedKFold split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html#sklearn.model_selection.StratifiedKFold
    """
    return [] # TODO: (BONUS) fix this

def bootstrap_sample(X, y=None, n_samples=None, random_state=None):
    """Split dataset into bootstrapped training set and out of bag test set.

    Args:
        X(list of list of obj): The list of samples
        y(list of obj): The target y values (parallel to X)
            Default is None (in this case, the calling code only wants to sample X)
        n_samples(int): Number of samples to generate. If left to None (default) this is automatically
            set to the first dimension of X.
        random_state(int): integer used for seeding a random number generator for reproducible results

    Returns:
        X_sample(list of list of obj): The list of samples
        X_out_of_bag(list of list of obj): The list of "out of bag" samples (e.g. left-over samples)
        y_sample(list of obj): The list of target y values sampled (parallel to X_sample)
            None if y is None
        y_out_of_bag(list of obj): The list of target y values "out of bag" (parallel to X_out_of_bag)
            None if y is None
    Notes:
        Loosely based on sklearn's resample():
            https://scikit-learn.org/stable/modules/generated/sklearn.utils.resample.html
        Sample indexes of X with replacement, then build X_sample and X_out_of_bag
            as lists of instances using sampled indexes (use same indexes to build
            y_sample and y_out_of_bag)
    """
    np.random.seed(random_state)

    X_sample = []
    X_indices = []
    y_sample = []

    if n_samples is None: # if number of samples generated is none, the number of samples is the first dimension of X
        n_samples = len(X)
    
    # adds random rows in X to be used as the training data
    for _ in range(n_samples):
        rand_int = np.random.randint(0, len(X))
        X_sample.append(X[rand_int])
        X_indices.append(rand_int)

        if y is not None:
            y_sample.append(y[rand_int]) # saves the training indices of y that correspond to the training indices of X
            
    X_out_of_bag = []
    y_out_of_bag = []

    # saves unselected rows that were not used for training to be used for testing
    for index, row in enumerate(X):
        if index not in X_indices:
            X_out_of_bag.append(row)
            if y is not None:
                y_out_of_bag.append(y[index])
    
    # if calling code only wants to sample x
    if len(y_sample) == 0:
        y_sample = None
    if len(y_out_of_bag) == 0:
        y_out_of_bag = None

    return X_sample, X_out_of_bag, y_sample, y_out_of_bag

def confusion_matrix(y_true, y_pred, labels):
    """Compute confusion matrix to evaluate the accuracy of a classification.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of str): The list of all possible target y labels used to index the matrix

    Returns:
        matrix(list of list of int): Confusion matrix whose i-th row and j-th column entry
            indicates the number of samples with true label being i-th class
            and predicted label being j-th class

    Notes:
        Loosely based on sklearn's confusion_matrix():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
    """
    
    # creates a blank matrix so it can be added to later, instead of having to create/append when adding to matrix
    matrix = [[0 for _ in range(len(labels))] for _ in range(len(labels))]
    
    for loc in range(len(y_true)):
        matrix[labels.index(y_true[loc])][labels.index(y_pred[loc])] += 1 # adds to the specific column's (predicted class) specific row (actual class)

    return matrix

def accuracy_score(y_true, y_pred, normalize=True):
    """Compute the classification prediction accuracy score.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        normalize(bool): If False, return the number of correctly classified samples.
            Otherwise, return the fraction of correctly classified samples.

    Returns:
        score(float): If normalize == True, return the fraction of correctly classified samples (float),
            else returns the number of correctly classified samples (int).

    Notes:
        Loosely based on sklearn's accuracy_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html#sklearn.metrics.accuracy_score
    """
    
    correct_class_num = 0

    # finds the number of correct classifications between y-true and (parallel) y-pred 
    for loc in range(len(y_true)):
        if y_true[loc] == y_pred[loc]: 
            correct_class_num += 1
    
    if not normalize:
        return correct_class_num # if only the number of correct classications is needed, the number is returned
    else: # if the proportion of correct classifications is needed (number of correct classifications/total number of classifcations), proportion is calculated and (later) returned
        correct_class_frac = round((correct_class_num/len(y_true)), 2)

    
    return correct_class_frac


def binary_precision_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the precision (for binary classification). The precision is the ratio tp / (tp + fp)
        where tp is the number of true positives and fp the number of false positives.
        The precision is intuitively the ability of the classifier not to label as
        positive a sample that is negative. The best value is 1 and the worst value is 0.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        precision(float): Precision of the positive class

    Notes:
        Loosely based on sklearn's precision_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_score.html
    """

    if labels is None:
        labels = []
        unique_keys = myutils.get_frequency(y_true)
        for key in unique_keys:
            # since get_frequency returns the frequency of each unique value
            # appending the key only puts in the unique values of y
            labels.append(key) 
    
    if pos_label is None:
        pos_label = labels[0] # sets positive value to be the first label

    tp = 0
    for loc in range(len(y_true)):
        if (y_true[loc] == y_pred[loc]) and (y_true[loc] == pos_label): 
            # captures matching true and pred, AND labels that are only the positive label
            tp += 1

    tp_fp = tp
    for loc in range(len(y_true)):
        if (y_true[loc] != pos_label) and (y_pred[loc] == pos_label): 
            # captures only the true values that are NOT the positive label AND the predictions that incorrectly predict posiitve label (aka false positive)
            tp_fp += 1 # only adds false positives since true positives is already calculated and added earlier 

    if tp_fp == 0: # prevents division by zero
        return 0
    else:
        return tp/tp_fp

def binary_recall_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the recall (for binary classification). The recall is the ratio tp / (tp + fn) where tp is
        the number of true positives and fn the number of false negatives.
        The recall is intuitively the ability of the classifier to find all the positive samples.
        The best value is 1 and the worst value is 0.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        recall(float): Recall of the positive class

    Notes:
        Loosely based on sklearn's recall_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html
    """
    
    if labels is None:
        labels = []
        unique_keys = myutils.get_frequency(y_true)
        for key in unique_keys:
            # since get_frequency returns the frequency of each unique value
            # appending the key only puts in the unique values of y
            labels.append(key)
    
    if pos_label is None:
        pos_label = labels[0] # sets positive value to be the first label

    tp = 0
    for loc in range(len(y_true)):
        if (y_true[loc] == y_pred[loc]) and (y_true[loc] == pos_label): 
            # captures pred that correctly classified the TRUE label
            tp += 1

    tp_fn = tp
    for loc in range(len(y_true)):
        if (y_true[loc] == pos_label) and (y_pred[loc] != pos_label):
            # captures only the true values that are actually positive AND the pred that is incorrectly classified as negative (aka the false negatives)
            tp_fn += 1 # only adds false negatives since true positives is already calculated and added earlier

    if tp_fn == 0: # prevents division by zero
        return 0
    else:
        return tp/tp_fn

def binary_f1_score(y_true, y_pred, labels=None, pos_label=None):
    """Compute the F1 score (for binary classification), also known as balanced F-score or F-measure.
        The F1 score can be interpreted as a harmonic mean of the precision and recall,
        where an F1 score reaches its best value at 1 and worst score at 0.
        The relative contribution of precision and recall to the F1 score are equal.
        The formula for the F1 score is: F1 = 2 * (precision * recall) / (precision + recall)

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of obj): The list of possible class labels. If None, defaults to
            the unique values in y_true
        pos_label(obj): The class label to report as the "positive" class. If None, defaults
            to the first label in labels

    Returns:
        f1(float): F1 score of the positive class

    Notes:
        Loosely based on sklearn's f1_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
    """

    if labels is None:
        labels = []
        unique_keys = myutils.get_frequency(y_true)
        for key in unique_keys:
            # since get_frequency returns the frequency of each unique value
            # appending the key only puts in the unique values of y
            labels.append(key)
    
    if pos_label is None:
        pos_label = labels[0] # sets positive value to be the first label

    # since F1 requries precision and recall, call the functions that calculate them to avoid redundant code
    precision = binary_precision_score(y_true, y_pred, labels, pos_label)
    recall = binary_recall_score(y_true, y_pred, labels, pos_label)

    if (precision + recall) == 0: # prevents division by zero
        return 0
    else:
        return (2 * (precision * recall / (precision + recall)))
