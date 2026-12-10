'''

'''

import pickle
import argparse
import csv
import random
import re
from pathlib import Path

N_COUNT = 1
DATA = 3
'''
1 --> claude
2 --> gemini
3 --> gpt
'''


data_path = ''

match DATA:
    case 1: data_path = './src/ngram_counting/ngram_dictionaries/claude_dict.pkl'
    case 2: data_path = './src/ngram_counting/ngram_dictionaries/gemini_dict.pkl'
    case 3: data_path = './src/ngram_counting/ngram_dictionaries/gpt_dict.pkl'


claude_list = {
    "./data/raw/intel_peer_review/calibration/claude/ICLR2021.calibration.claude-sonnet-3.5v2.csv",
    "./data/raw/intel_peer_review/calibration/claude/ICLR2022.calibration.claude-sonnet-3.5v2.csv",
    "./data/raw/intel_peer_review/calibration/claude/NeurIPS2021.calibration.claude-sonnet-3.5v2.csv",
    "./data/raw/intel_peer_review/calibration/claude/NeurIPS2022.calibration.claude-sonnet-3.5v2.csv"
}

gemini_list = {
    "./data/raw/intel_peer_review/calibration/gemini/ICLR2021.calibration.gemini-1.5-pro-002.csv",
    "./data/raw/intel_peer_review/calibration/gemini/ICLR2022.calibration.gemini-1.5-pro-002.csv",
    "./data/raw/intel_peer_review/calibration/gemini/NeurIPS2021.calibration.gemini-1.5-pro-002.csv",
    "./data/raw/intel_peer_review/calibration/gemini/NeurIPS2022.calibration.gemini-1.5-pro-002.csv"
}

gpt_list = {
    "./data/raw/intel_peer_review/calibration/gpt4o/ICLR2021.calibration.gpt-4o.csv",
    "./data/raw/intel_peer_review/calibration/gpt4o/ICLR2022.calibration.gpt-4o.csv",
    "./data/raw/intel_peer_review/calibration/gpt4o/NeurIPS2021.calibration.gpt-4o.csv",
    "./data/raw/intel_peer_review/calibration/gpt4o/NeurIPS2022.calibration.gpt-4o.csv"
}


'''
text read file from the assignments
'''
def test_read(filename, size=None):
    """Lowercase and collapse whitespace runs, then optionally take a prefix.

    Preserve a single boundary space if the input starts/ends in whitespace.
    Try UTF-8 first, with ISO-8859-15 as the historical corpus fallback.
    File/access errors are deliberately not swallowed.
    """
    path = Path(filename)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="iso-8859-15")
    text = re.sub(r"\s+", " ", text).lower()
    if size is not None:
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError("size must be a nonnegative integer or None")
        text = text[:size]
    return text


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


'''
Creates dictionaries for every text in text list and creates one
ultimate dictionary with all of the transitions and counts within it.
'''
def create_ngram_dict(text_list):
    all_transitions = {}

    for text in text_list:
        loaded_text = test_read(text)
        tokenized = tokenize(loaded_text)
        transitions = ngram_conditional_frequencies(tokenized, N_COUNT)

        for state in transitions:
            if state not in all_transitions:
                all_transitions[state] = transitions[state].copy()
            else:
                for transition in transitions[state]:
                    if transition in all_transitions[state]:
                        all_transitions[state][transition] += transitions[state][transition]
                    else:
                        all_transitions[state][transition] = transitions[state][transition]

    return all_transitions


'''
saves the dictionary to a file
'''
def save_dict(data):
    with open(data_path, 'wb') as fp:
        pickle.dump(data, fp)


'''
unsaves the dictionary from a file
'''
def unsave_dict():
    with open(data_path, 'rb') as fp:
        return pickle.load(fp)

    return 0


'''
gives the percentage chance of the next word appearing given the current state
'''
def ngram_frequency_to_percent(transition_list, state, next_word):
    total_count = 0

    for count in transition_list[state]:
        total_count += transition_list[state][count]

    if next_word in transition_list[state]:
        return transition_list[state][next_word] / total_count
    else:
        return 0.0


def score_text(text, ngram_dict):
    total_transitions = 0
    score = 0

    for i in range(len(text) - 1):
        score += ngram_frequency_to_percent(ngram_dict, (text[i],), (text[i+1],))
        total_transitions += 1

    return score / total_transitions


save_dict(create_ngram_dict(gpt_list))
