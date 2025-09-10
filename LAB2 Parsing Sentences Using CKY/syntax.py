#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Submit just this file, no zip, no additional files
# -------------------------------------------------

# precision = match / sys
# recall = match / ref

# Students:
#     - ABOUD Ibrahim
#     - BOUYAKOUB Rayane

"""QUESTIONS/ANSWERS

----------------------------------------------------------
Q1: "If PoS tagging is used with CKY, there will be no ambiguities". True or False? Justify.

A1: False, justification : ambiguities may happen because we can have multiple 
valid parse trees for the same sentence, and this is due to the fact that a word 
can accept multiple tags as the same time "fish can be a noun, a verb..etc", so Pos does
not solve that kind of ambiguity.

----------------------------------------------------------

----------------------------------------------------------
Q2: If PoS tagging is used with CKY, there will be no out-of-vocabulary problem". True or False? Justify.

A2: False, justification : the Pos tagging does not necessarily have a tag
for every single word in the dictionary, there are some words that are not
recognised by the tagger, hence the existence of words without assigned tags, 
which means that if those words appear in a sentence, that sentence will not 
be parsable , and so the Out-of-vocabulary problem will occur
conclusion : Pos tagging will not completely eliminate the out-of-vocabulary problem

----------------------------------------------------------
"""

import re
import random
from typing import Dict, List, Tuple, Set


# ======================================================
#                   Analyse CKY
# ======================================================

class CKY:
    def __init__(self, gram: List[Tuple[str, str, str]], lex: Dict[str, List[str]]):
        # Grammar
        self.gram = gram # list((A, B, C)| (A, B)) : A -> B C | A -> B
        self.lex = lex # word --> liste(PoS)

    # TODO: Complete this method
    def parse(self, sent: List[str]) -> List[List[List[Tuple[str, int, int, int]]]]:
        T = []
        N = len(sent)
        for i in range(N):
            T.append([[] for j in range(N)])
            word = sent[i]
            for A in self.lex[word]: # The word is supposed to exist in the lexicon
                T[i][i].append((A, -1, -1, -1)) # All possible leaves are added
                for G in self.gram :
                    if(len(G)==2):
                        A,B = G
                        iB = next((i for i, tup in enumerate(T[i][i]) if tup[0] == B), -1)
                        if iB != -1  :
                            T[i][i].append((A,-1,iB,-1))
            
        # Complete here
        for i in range(N-2, -1, -1): # from N-1 to 1 if index starts with 1
            for j in range(i+1,N):   # from i+1 to N if index starts with 1
                for k in range(i,j): # from i to j-1 if index starts with 1
                    for G in self.gram :
                        if(len(G)==3 ):
                            A,B,C = G
                            iB = next((i for i, tup in enumerate(T[i][k]) if tup[0] == B), -1)
                            iC = next((i for i, tup in enumerate(T[k+1][j]) if tup[0] == C), -1)
                            if iB != -1 and iC != -1 :
                                T[i][j].append((A,k,iB,iC))

                        elif(len(G)==2):
                            A,B = G
                            iB = next((i for i, tup in enumerate(T[i][k]) if tup[0] == B), -1)
                            if iB != -1  :
                                T[i][j].append((A,k,iB,-1))


        return T


    def export_json(self):
        return self.__dict__.copy()

    def import_json(self, data):
        for key in data:
            self.__dict__[key] = data[key]

# ======================================================
#                Parsing
# ======================================================

# TODO: complete this function
def pr_eval(ref, sys):
    # helper function that counts how many arcs in a tree
    def count(tree): # counts how many arcs in a tree
        if len(tree)==3:
            return 2+count(tree[1])+count(tree[2])
        elif len(tree)==2:
            if len(tree)==2 and not isinstance(tree[0], tuple) and not isinstance(tree[1], tuple) : # we are dealing with a leaf
                return 0
            else:
                return 1 + count(tree[1])
    
    # another helper function that counts how many arcs match between the two trees (ref and sys)
    def countMatch(ref,sys) : # counts how many matching arcs between two trees "similarity"
        count = 0
        for childRef in ref[1:]:
            for childSys in sys[1:]:
                if  (len(childSys)==2 and not isinstance(childSys[0], tuple) and not isinstance(childSys[1], tuple)) and (len(childRef)==2 and not isinstance(childRef[0], tuple) and not isinstance(childRef[1], tuple)):# a ridiculously long condition to check that both of the trees are actually leaves
                    if  childSys == childRef :
                        count = count + 1
                elif not (len(childSys)==2 and not isinstance(childSys[0], tuple) and not isinstance(childSys[1], tuple)) and not (len(childRef)==2 and not isinstance(childRef[0], tuple) and not isinstance(childRef[1], tuple)):# a ridiculously long condition to check that both of the trees are actually not leaves
                    if childSys[0]== childRef[0]:
                        count = count + 1 + countMatch(childRef,childSys)
        return count
    
    # here the pr_eval function actually starts
    if (ref == sys):
        return 1.,1.
    elif ref != None and sys !=None:
        if not (len(sys)==2 and not isinstance(sys[0], tuple) and not isinstance(sys[1], tuple)) and not(len(ref)==2 and not isinstance(ref[0], tuple) and not isinstance(ref[1], tuple)):# a ridiculously long condition to check that both of the trees are not leaves
            if(sys[0]==ref[0]):
                TP = countMatch(ref,sys)
                return TP/count(sys), TP/count(ref)
            
    return 0., 0.

def construct(T, sent, i, j, pos):
    A, k, iB, iC = T[i][j][pos]
    #A = A.upper()
    if k >= 0:
        left = construct(T, sent, i, k, iB)
        if iC == -1:
            return (A, left)
        right = construct(T, sent, k+1, j, iC)
        return (A, left, right)
    return (A, sent[i])

def parse_tuple(string):
    string = re.sub(r'([^\s(),]+)', "'\\1'", string)
    #print(string)
    try:
        s = eval(string)
        if type(s) == tuple:
            return s
        return
    except:
        return

class Syntax():
    def __init__(self):
        self.eval = []

    def _parse(self, sent):
        r = None
        T = self.model.parse(sent)
        n = len(sent) - 1
        # for i in range(n+1):
        #     for j in range(i, n+1):
        #         print(i+1, j+1, T[i][j])
        for pos in range(len(T[0][n])):
            if T[0][n][pos][0] == 'S':
                # print('bingo')
                r = construct(T, sent, 0, n, pos)
                break
        return r

    def parse(self, sent: str):
        return self._parse(sent.strip().lower().split())

    def load_model(self, url):
        f = open(url, 'r')
        lex = {}
        gram = []
        for l in f: # line-by-line reading
            l = l.strip()
            if len(l) < 3 or l.startswith('#') :
                continue
            info = l.split('	')
            if len(info) == 2:
                if info[1][0].isupper():
                    gram.append((info[0], info[1]))
                else:
                    if not info[1] in lex:
                        lex[info[1]] = []
                    lex[info[1]].append(info[0])
            elif len(info) == 3:
                gram.append((info[0], info[1], info[2]))
        self.model = CKY(gram, lex)
        f.close()


    def load_eval(self, url):
        f = open(url, 'r')
        for l in f: # line-by-line reading
            l = l.strip()
            if len(l) < 5 or l.startswith('#'):
                continue
            info = l.split('	')
            
            self.eval.append((info[0], parse_tuple(info[1])))

    def evaluate(self, n):
        if n == -1:
            S = self.eval
            n = len(S)
        else :
            S = random.sample(self.eval, n)
        P, R = 0.0, 0.0
        for i in range(n):
            test = S[i]
            print('=======================')
            print('sent:', test[0])
            print('ref tree:', test[1])
            tree = self.parse(test[0])
            print('sys tree:', tree)
            P_i, R_i = pr_eval(test[1], tree)
            print('P, R:', P_i, R_i)
            P += P_i
            R += R_i

        P, R = P/n, R/n
        print('---------------------------------')
        print('P, R: ', P, R)



# ======================================================
#        Graph generation (Dot language)
# ======================================================

def generate_node(node, id=0):
    # If the node does not exist
    if node is None:
        return 0, ''
    # If the node is final
    nid = id + 1
    if len(node) < 3:
        return nid, 'N' + str(id) + '[label="' + node[0] + "=" + node[1] + '" shape=box];\n'
    # Otherzise,
    # If there are children, print if else
    res = 'N' + str(id) + '[label="' + node[0] + '"];\n'
    nid_l = nid
    nid, code = generate_node(node[1], id=nid_l)
    res += code
    res += 'N' + str(id) + ' ->  N' + str(nid_l) + ';\n'
    if len(node) > 2:
        nid_r = nid
        nid, code = generate_node(node[2], id=nid_r)
        res += code
        res += 'N' + str(id) + ' ->  N' + str(nid_r) + ';\n'
    return nid, res

def generate_graphviz(root, url):
    res = 'digraph Tree {\n'
    id, code = generate_node(root)
    res += code
    res += '}'
    f = open(url, 'w')
    f.write(res)
    f.close()


# ======================================================
#                       TESTES
# ======================================================

# Test in the lecture
def test_cky():
    parser = Syntax()
    parser.load_model('data/gram1.txt')
    sent = 'la petite forme une petite phrase'
    result = "('S', ('NP', ('D', 'la'), ('N', 'petite')), ('VP', ('V', 'forme'), ('NP', ('D', 'une'), ('AP', ('J', 'petite'), ('N', 'phrase')))))"
    tree = parser.parse(sent)
    print('Real Result: ', result)
    print('My Result: ', tree)
    generate_graphviz(tree, 'parse_tree.gv')

# test the pr evaluation
def test_eval_tree():
    t1 = ('A', ('B', 'b'), ('C', ('A', 'a'), ('B', ('A', 'a'), ('C', 'c'))))
    t2 = ('A', ('B', 'b'), ('C', ('B', 'b'), ('D', 'd')))
    t3 = ('A', ('B', 'b'), ('C', ('B', 'b')))
    print('Real: (0., 0.), Found: ', pr_eval(None, t1))
    print('Real: (1., 1.), Found: ', pr_eval(None, None))
    print('Real: (0.5, 0.333), Found: ', pr_eval(t1, t2))
    print('Real: (0.333, 0.5), Found: ', pr_eval(t2, t1))
    print('Real: (1., 0.75), Found: ', pr_eval(t2, t3))
    print('Real: (1., 1.), Found: ', pr_eval(t1, t1))

# evaluate an existing example
def test_evaluate():
    parser = Syntax()
    parser.load_model('data/gram1.txt')
    parser.load_eval('data/test1.txt')
    parser.evaluate(-1)


if __name__ == '__main__':
    test_cky()
    test_eval_tree()
    test_evaluate()
