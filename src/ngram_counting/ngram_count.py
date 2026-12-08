'''

'''

import argparse
import csv
import random
import re
from pathlib import Path

N_COUNT = 2
text_list = {
    "test_text1.csv",
    "test_text2.csv"
}

def test_read(filename):
    return (Path(__file__).parent / filename).read_text()

'''
Functions from our markov generator file
'''
def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())

def ngram_conditional_frequencies(tokens, n):
    """counts[state][next_word] = how many times next_word came right after the n-word state."""
    counts = {}
    for i in range(len(tokens) - n):
        state = tuple(tokens[i:i + n])
        next_word = tokens[i + n]
        row = counts.setdefault(state, {})
        row[next_word] = row.get(next_word, 0) + 1
    return counts

'''
imported functions end
'''

def create_ngram_dict(text_list):
    all_transitions = {}

    for text in text_list:
        loaded_text = test_read(text)
        tokenized = tokenize(loaded_text)
        transitions = ngram_conditional_frequencies(tokenized, N_COUNT)

        if all_transitions == False:
            all_transitions = transitions
            continue
        
        for state in transitions:
            if all_transitions[state]:
                for transition in state:
                    if all_transitions[state][transition]:
                        all_transitions[state][transition] += state[transition]
                    else:
                        all_transitions[state][transition] = state[transition]
            else:
                all_transitions[state] = transitions[state]

    return all_transitions

print(create_ngram_dict(text_list))
