from graphviz import Graph
from mysklearn import myutils

class MyDecisionTreeClassifier:
    """Represents a decision tree classifier.

    Attributes:
        X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples
        tree(nested list): The extracted tree model.

    Notes:
        Loosely based on sklearn's DecisionTreeClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyDecisionTreeClassifier.
        """
        self.X_train = None
        self.y_train = None
        self.tree = None

    def fit(self, X_train, y_train):
        """Fits a decision tree classifier to X_train and y_train using the TDIDT
        (top down induction of decision tree) algorithm.

        Args:
            X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since TDIDT is an eager learning algorithm, this method builds a decision tree model
                from the training data.
            Build a decision tree using the nested list representation described in class.
            On a majority vote tie, choose first attribute value based on attribute domain ordering.
            Store the tree in the tree attribute.
            Use attribute indexes to construct default attribute names (e.g. "att0", "att1", ...).

            Recursively calls build_tree function
        """

        self.X_train = X_train
        self.y_train = y_train
        self.tree = []
        self.tree = self.build_tree(X_train, y_train, list(range(len(X_train[0]))), len(y_train))
        
    def build_tree(self, X_train, y_train, current_att, prev_length):
        """Recursively builds the decision tree using X_train and y_train using the TDIDT

        Args:
            X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
                X_train gets split up recursively
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples
                y_train gets split up recursively
            current_att(list of int): The size of the current X_train:
                Used to check if the partition is empty
            prev_length(int): the number of instances in the previous attribute
                to calculate the fraction

        Notes:
            This is a recursive function
        """
        if myutils.all_same_values(y_train): # checks to see if all instances have same class label
            return ["Leaf", y_train[0], len(y_train), prev_length]
        
        indices = []
        for key in myutils.get_frequency(y_train): # finds most frequent class labels (if no more attributes and still don't have same class label)
            if myutils.get_frequency(y_train)[key] == max(myutils.get_frequency(y_train).values()):
                indices.append(key) 

        indices.sort() # if there is a tie in most frequent class label

        if len(current_att) == 0: # returns leaf of most frequent class label/first alphabetically
            return ["Leaf", indices[0], len(y_train), prev_length]

        att_to_split_index = myutils.attribute_to_split(X_train, y_train, current_att) # finds index of attribute with lowest entropy
        tree = ["Attribute", "att" + str(att_to_split_index)]

        all_attr_dict = myutils.get_frequency(myutils.get_col(self.X_train, att_to_split_index)) 
        all_attr = sorted(all_attr_dict) # sorts attributes alphabetically, so first alphabetical attribute shows up first

        subsets = myutils.partition_data(X_train, y_train, att_to_split_index) # splits data based on attribute with lowest entropy

        curr_row = []
        for key in subsets:
            curr_row.extend(subsets[key][0]) # gets all X values from current row
        
        all_col = myutils.get_col(curr_row, att_to_split_index)
        for attr in all_attr: 
            if attr not in all_col:
                subsets[attr] = ([],[]) # used to check if all values for an attribute appears in partition

        for subset in subsets: # if not all values appear for partition, a leaf is returned of the most frequent value
            if len(subsets[subset][0]) == 0:
                return ["Leaf", indices[0], len(y_train), prev_length]
        
        prev_length = len(y_train)

        for subset in subsets:
            X_temp = subsets[subset][0] # all x data of partition
            y_temp = subsets[subset][1] # all y data of partition

            attribute_copied = current_att.copy()
            attribute_copied.remove(att_to_split_index) # removes attribute, so it is not considered when calculating entropy of further subtree
            sub_tree = self.build_tree(X_temp, y_temp, attribute_copied, prev_length)
        
            tree.append(["Value", subset, sub_tree]) # appends attribute to a value

        return tree



    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        
        y_pred = []

        for test in X_test:
            curr_tree = self.tree
            
            while curr_tree[0] != "Leaf": # continues down tree until it reaches a leaf node
                
                if curr_tree[0] == "Attribute":
                    attr_num = int(curr_tree[1][3]) # saves attribute index to check if value in X_test is same as value in attribute

                curr_subtree = curr_tree[2:]
                for sub in curr_subtree: # finds the attribute value that equals the test's value for the same attribute
                    if sub[1] == test[attr_num]:
                        curr_tree = sub[2]

                if curr_tree[0] == "Leaf":
                    y_pred.append(curr_tree[1])

        return y_pred 

    def print_decision_rules(self, attribute_names=None, class_name="class"):
        """Prints the decision rules from the tree in the format
        "IF att == val AND ... THEN class = label", one rule on each line.

        Args:
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).
            class_name(str): A string to use for the class name in the decision rules
                ("class" if a string is not provided and the default name "class" should be used).

        Note: calls a inner recursive function
        """
        
        if attribute_names is None: # in case no attribute_names are given, names are put into att0, att1, ... format
            attribute_names = []
            for i in range(len(self.X_train[0])):
                attribute_names.append("att" + str(i))

        def find_rules_recursive(curr_tree, ls_rule): # this function is iteratively called to traverse down each branch/leaf in tree
            subtree_type = curr_tree[0]

            if subtree_type == "Leaf":
                rule = "IF " + " AND ".join(ls_rule) + " THEN " + class_name + " = " + curr_tree[1] # joins all conditions together
                print(rule)
                return

            if subtree_type == "Attribute": 
                att_index = int(curr_tree[1][3])

                for i in range(2, len(curr_tree)):
                    value_branch = curr_tree[i]
                    subtree = value_branch[2]

                    new_condition = str(attribute_names[att_index]) + " == " + str(value_branch[1])

                    find_rules_recursive(subtree, ls_rule + [new_condition]) # traverses down tree, adding each attribute and value to list

        find_rules_recursive(self.tree, [])
        

    # BONUS method
    def visualize_tree(self, dot_fname, pdf_fname, attribute_names=None):
        """BONUS: Visualizes a tree via the open source Graphviz graph visualization package and
        its DOT graph language (produces .dot and .pdf files).

        Args:
            dot_fname(str): The name of the .dot output file.
            pdf_fname(str): The name of the .pdf output file generated from the .dot file.
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).

        Notes:
            Graphviz: https://graphviz.org/
            DOT language: https://graphviz.org/doc/info/lang.html
            You will need to install graphviz in the Docker container as shown in class to complete this method.
        """

        if attribute_names is None: # in case no attribute_names are given, names are put into att0, att1, ... format
            attribute_names = []
            for i in range(len(self.X_train[0])):
                attribute_names.append("att" + str(i))
        
        g = Graph(filename=dot_fname)
        g.attr(rankdir='TB')  #top-to-bottom layout

        node_counter = 0 # node counter needed since an attribute can appear more than once in the tree -- need to differentiate Attribute nodes

        def find_nodes_recursive(curr_tree, last_att, value_label): # this function traverses each branch/leaf in tree, creating a node to be output into a pdf file
            nonlocal node_counter # needs to be nonlocal or else the leaf nodes will connect to attributes that are not meant for them (differentiates nodes)
            subtree_type = curr_tree[0] # this function is similar to the print_decision_rules function 

            node_id = f"node{node_counter}" # creates a unique name for each node
            node_counter += 1 

            if subtree_type == "Leaf":
                leaf_label = f"{curr_tree[1]} ({round(curr_tree[2]/curr_tree[3] * 100, 2)}%)"
                g.node(node_id, label = leaf_label)

                if last_att != "": # creates an edge between each leaf and attribute, with value on relationship line 
                    g.edge(last_att,node_id, label = str(value_label))
                return
            
            if subtree_type == "Attribute":
                prev_att = last_att # saves the last attribute name to check if it is the first attribute

                att_index = int(curr_tree[1][3]) # finds which attribute is being split upon
                last_att = str(attribute_names[att_index]) 

                g.node(node_id, label = last_att, shape = "box") # creates an attribute node
                
                if prev_att != "": 
                # if attribute is first attribute being split on, program 
                # should not create an edge (since there is nothing to conenct to yet)
                    g.edge(prev_att, node_id, label = str(value_label))

                for i in range(2, len(curr_tree)): # similar to print_decision_rules function, need to traverse down each branch
                    value_branch = curr_tree[i]
                    value_label = str(value_branch[1])
            
                    subtree = value_branch[2]

                    find_nodes_recursive(subtree, node_id, value_label)
        

        find_nodes_recursive(self.tree, "", "")

        #save as PDF
        g.render(pdf_fname, format='pdf',cleanup=True)