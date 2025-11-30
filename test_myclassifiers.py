from mysklearn.myclassifiers import MyDecisionTreeClassifier


def test_decision_tree_classifier_fit():
    myTree = MyDecisionTreeClassifier()

    # interview dataset
    X_train_interview = [
        ["Senior", "Java", "no", "no"], # False
        ["Senior", "Java", "no", "yes"], # False
        ["Mid", "Python", "no", "no"], # True
        ["Junior", "Python", "no", "no"], # True
        ["Junior", "R", "yes", "no"], # True
        ["Junior", "R", "yes", "yes"], # False
        ["Mid", "R", "yes", "yes"], # True
        ["Senior", "Python", "no", "no"], # False
        ["Senior", "R", "yes", "no"], # True
        ["Junior", "Python", "yes", "no"], # True
        ["Senior", "Python", "yes", "yes"], # True
        ["Mid", "Python", "no", "yes"], # True
        ["Mid", "Java", "yes", "no"], # True
        ["Junior", "Python", "no", "yes"] # False
    ]
    y_train_interview = ["False", "False", "True", "True", "True", "False", "True", "False", "True", "True", "True", "True", "True", "False"]

    # note: this tree uses the generic "att#" attribute labels because fit() does not and should not accept attribute names
    # note: the attribute values are sorted alphabetically
    tree_interview = \
            ["Attribute", "att0",
                ["Value", "Junior", 
                    ["Attribute", "att3",
                        ["Value", "no", 
                            ["Leaf", "True", 3, 5]
                        ],
                        ["Value", "yes", 
                            ["Leaf", "False", 2, 5]
                        ]
                    ]
                ],
                ["Value", "Mid",
                    ["Leaf", "True", 4, 14]
                ],
                ["Value", "Senior",
                    ["Attribute", "att2",
                        ["Value", "no",
                            ["Leaf", "False", 3, 5]
                        ],
                        ["Value", "yes",
                            ["Leaf", "True", 2, 5]
                        ]
                    ]
                ]
            ]
    

    myTree.fit(X_train_interview, y_train_interview)

    assert myTree.tree == tree_interview

    # iphone dataset
    X_train_iphone = [
        [1, 3, "fair"], # no
        [1, 3, "excellent"], # no
        [2, 3, "fair"], # yes
        [2, 2, "fair"], # yes
        [2, 1, "fair"], # yes
        [2, 1, "excellent"], # no
        [2, 1, "excellent"], # yes 
        [1, 2, "fair"], # no
        [1, 1, "fair"], # yes
        [2, 2, "fair"], # yes
        [1, 2, "excellent"],# yes
        [2, 2, "excellent"], # yes
        [2, 3, "fair"], # yes
        [2, 2, "excellent"], # no
        [2, 3, "fair"] # yes
    ]
    
    y_train_iphone = ["no", "no", "yes", "yes", "yes", "no", "yes", "no", "yes", "yes", "yes", "yes", "yes", "no", "yes"]
    
    myTree.fit(X_train_iphone, y_train_iphone)

    # note: this tree has multiple clashes, and it is resolved by
    # taking the majority voting

    # note: since there are an tie in majority voting, the class label
    # that comes first alphabetically is the assigned class (in this case, class "no")
    tree_iphone = \
            ["Attribute", "att0",
                ["Value", 1, 
                    ["Attribute", "att1",
                        ["Value", 1,
                            ["Leaf", "yes", 1, 5]
                        ], 
                        ["Value", 2,
                            ["Attribute", "att2", 
                                ["Value", "excellent", 
                                    ["Leaf", "yes", 1, 2]
                                ],
                                ["Value", "fair", 
                                    ["Leaf", "no", 1, 2]
                                ] 
                            ]
                        ],
                        ["Value", 3, 
                            ["Leaf", "no", 2, 5]
                        ]
                    ]
                ],
                ["Value", 2,
                    ["Attribute", "att2",
                        ["Value", "excellent",
                            ["Leaf", "no", 4, 10]
                        ],
                        ["Value", "fair",
                            ["Leaf", "yes", 6, 10]
                        ]
                    ]
                ]
            ]

    assert myTree.tree == tree_iphone


def test_decision_tree_classifier_predict():
    myTree = MyDecisionTreeClassifier()
    
    # interview dataset
    X_train_interview = [
        ["Senior", "Java", "no", "no"],
        ["Senior", "Java", "no", "yes"],
        ["Mid", "Python", "no", "no"],
        ["Junior", "Python", "no", "no"],
        ["Junior", "R", "yes", "no"],
        ["Junior", "R", "yes", "yes"],
        ["Mid", "R", "yes", "yes"],
        ["Senior", "Python", "no", "no"],
        ["Senior", "R", "yes", "no"],
        ["Junior", "Python", "yes", "no"],
        ["Senior", "Python", "yes", "yes"],
        ["Mid", "Python", "no", "yes"],
        ["Mid", "Java", "yes", "no"],
        ["Junior", "Python", "no", "yes"]
    ]
    y_train_interview = ["False", "False", "True", "True", "True", "False", "True", "False", "True", "True", "True", "True", "True", "False"]

    myTree.fit(X_train_interview, y_train_interview)

    X_test_interview = [["Junior", "Java", "yes", "no"], ["Junior", "Java", "yes", "yes"]]

    assert myTree.predict(X_test_interview) == ["True", "False"]
    
    X_train_iphone = [
        [1, 3, "fair"], # no
        [1, 3, "excellent"], # no
        [2, 3, "fair"], # yes
        [2, 2, "fair"], # yes
        [2, 1, "fair"], # yes
        [2, 1, "excellent"], # no
        [2, 1, "excellent"], # yes 
        [1, 2, "fair"], # no
        [1, 1, "fair"], # yes
        [2, 2, "fair"], # yes
        [1, 2, "excellent"],# yes
        [2, 2, "excellent"], # yes
        [2, 3, "fair"], # yes
        [2, 2, "excellent"], # no
        [2, 3, "fair"] # yes
    ]
    
    y_train_iphone = ["no", "no", "yes", "yes", "yes", "no", "yes", "no", "yes", "yes", "yes", "yes", "yes", "no", "yes"]
    
    myTree.fit(X_train_iphone, y_train_iphone)
    
    X_test_iphone = [[2, 2, "fair"], [1, 1, "excellent"]]

    assert myTree.predict(X_test_iphone) == ["yes", "yes"]

    
    
