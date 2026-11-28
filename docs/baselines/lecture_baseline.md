# Presentation Summary

## Overview

**Overview**

Supervised learning is a process of providing input data as well as correct output data to the machine learning model.

**Steps**

Supervised Learning Supervised learning is the types of machine learning in which machines are trained using well "labelled" training data, and on basis of that data, machines predict the output. In supervised learning, the training data provided to the machines work as the supervisor that teaches the machines to predict the output correctly. It applies the same concept as a student learns in the supervision of the teacher.

The aim of a supervised learning algorithm is to find a mapping function to map the input variable(x) with the output variable(y). Although decision trees can be applied to many learning problems, we will begin with the simplest case: binary classification The decision tree model of learning Do people like movies of Amitabachan?

**Key Points for Revision**

- Supervised Learning Supervised learning is the types of machine learning in which machines are trained using well "labelled" training data, and on basis of that data, machines predict the output.
- Although decision trees can be applied to many learning problems, we will begin with the simplest case: binary classification The decision tree model of learning Do people like movies of Amitabachan?.

---

## Amitabh Bacchan Fiction

**Definition**

Abhishek Bacchan Action Abhishek Bacchan Fiction Abhishek Bacchan Romance.

**Explanation**

Lead Actor Genre Hit(Y/N) Amitabh Bacchan Action.

---

## Class Small Medium Large Small Large

**Overview**

Test Set Tree Induction algorithm Training Set Decision Tree.

**Steps**

Test Data Start from the root of tree. Decision Tree Classification Task Apply Model Induction Deduction Learn Model Tid. Apply Model to Test Data Refund MarSt TaxInc YES Married Single, Divorced.

---

## Refund MarSt TaxInc Married Single, Divorced

Splitting Attributes Training Data Model: Decision Tree Another Example of Decision Tree Tid Refund Marital Status Taxable Income Cheat.

---

## MarSt Refund TaxInc Married

**Definition**

There could be more than one tree that fits the same data!

**Explanation**

Decision Tree Classification Task Apply Model Induction Deduction Learn Model Tid.

---

## ID3 (Iterative Dichotomiser 3)

**Purpose**

is a leaf node labeled as yt.

**Algorithm**

```
If Dt contains records that belong the same class yt, then t
If Dt is an empty set, then t is a leaf node labeled by the
If Dt contains records that belong to more than one class,
Recursively apply the procedure to each subset.
```

#### Refund Don’t Cheat

**Definition**

Tid Refund Marital Status Taxable Income Cheat.

**Explanation**

Working Idea At any node t:.

---

## 1. Select a feature

**Purpose**

It does NOT specify how to choose the best attribute It is just a generic tree-building procedure Pseudocode Idea.

**Algorithm**

```
Hunt(D):
if all samples same class:
return leaf
else:
choose attribute A
split D into subsets
for each subset:
apply Hunt recursively
Split the records based on an attribute test that optimizes
```

---

## What about this split?

Splitting Based on Ordinal Attributes Size Small Medium Large Size {Medium, Large} {Small} Size {Small, Medium} {Large} Size {Small, Large} {Medium} Splitting Based on Continuous Attributes Different ways of handling Discretization to form an ordinal categorical attribute.

---

## Static – discretize once at the beginning

**Definition**

Dynamic – ranges can be found by equal interval bucketing, equal frequency bucketing (percentiles), or clustering.

**Explanation**

consider all possible splits and finds the best cut. can be more compute intensive Splitting Based on Continuous Attributes Taxable Income > 80K? Split the records based on an attribute test that optimizes certain.

---

## Family Sports Luxury c10

**Definition**

Which test condition is the best?

**Explanation**

How to determine the Best Split Greedy approach:. Nodes with homogeneous class distribution are preferred Need a measure of node impurity:.

---

## Single Variable Decision Trees

**Overview**

ID3 (Iterative Dichotomiser 3) is a specific implementation of decision tree learning.

**Steps**

Classifications are done with asking questions over only one variable Hybrid Decision Trees - Classifications are done with asking questions over both single and multiple variables Multiple Variables Decision Trees - Classifications are done with asking questions over multiple variables. Quinlan was a computer science researcher in data mining, and decision theory. Choose attribute with maximum IG Split dataset Repeat recursively.

---

## (ID3) – Impurity Measure Entropy

**Concept**

Best split →maximum IG Situation Entropy Meaning All same class Pure (no uncertainty).

**Formula**

`Entropy = impurity measure`

**Formula**

`Information Gain = reduction in entropy`

---

## Some uncertainty

**Concept**

Information Gain (IG) measures how much uncertainty is reduced after splitting data. 🔸Entropy measures how impure or uncertain a dataset is. Difference = Information Gain Before split:.

Big reduction →good split Outlook Humidity Play Sunny High Sunny High Overcast High.

**Formula**

`Information Gain = Reduction in Entropy`

**Formula**

`Entropy = Impurity Measure`

**Formula**

`Before split →entropy = high`

**Formula**

`After split →entropy = lower`

---

## Rain Normal

**Steps**

Computing Information-Gain for Continuous-Valued Attributes Let attribute A be a continuous-valued attribute Must determine the best split point for A Sort the value A in increasing order Typically, the midpoint between each pair of adjacent values is considered as a possible split point. (ai+ai+1)/2 is the midpoint between the values of ai and ai+1 The point with the minimum expected information requirement for A is selected as the split-point for A Split:. Lead Actor Genre Hit(Y/N) Amitabh Bacchan Action.

**Example**

D1 is the set of tuples in D satisfying A ≤ split-point, and D2 is the set of tuples in D satisfying A > split-point Worked examples:.

---

## Pros of ID3 Algorithm

Builds decision tree in minimum steps Each level benefits from previous level choices Whole dataset is scanned to create tree.

---

## Cons of ID3 Algorithm

**Definition**

Tree can not be updated when new data is classified incorrectly, instead a new tree must be generated.

**Explanation**

Only one attribute at a time is tested for making a decision. Can not work with defective data Can not work with numerical attributes Decision Tree Boundary Decision Tree Boundary.

## Key Takeaways

- Supervised learning is a process of providing input data as well as correct output data to the machine learning model.
- Abhishek Bacchan Action Abhishek Bacchan Fiction Abhishek Bacchan Romance.
- Test Set Tree Induction algorithm Training Set Decision Tree.
- Splitting Attributes Training Data Model: Decision Tree Another Example of Decision Tree Tid Refund Marital Status Taxable Income Cheat.
- There could be more than one tree that fits the same data!.
- If Dt is an empty set, then t is a leaf node labeled by the.
- It does NOT specify how to choose the best attribute It is just a generic tree-building procedure Pseudocode Idea.
- Splitting Based on Ordinal Attributes Size Small Medium Large Size {Medium, Large} {Small} Size {Small, Medium} {Large} Size {Small, Large} {Medium} Splitting Based on Continuous Attributes Different ways of handling Discretization to form an ordinal categorical attribute.
- Dynamic – ranges can be found by equal interval bucketing, equal frequency bucketing (percentiles), or clustering.
- How to determine the Best Split Greedy approach:.
- ID3 (Iterative Dichotomiser 3) is a specific implementation of decision tree learning.
- Best split →maximum IG Situation Entropy Meaning All same class Pure (no uncertainty).
- Information Gain (IG) measures how much uncertainty is reduced after splitting data.
- Step 2: Compute Information Gain for Each Attribute.
- Builds decision tree in minimum steps Each level benefits from previous level choices Whole dataset is scanned to create tree.
- Tree can not be updated when new data is classified incorrectly, instead a new tree must be generated.