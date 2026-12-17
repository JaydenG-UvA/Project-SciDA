'''

'''

import pickle
from datasets import load_dataset
import re
from pathlib import Path
import matplotlib.pyplot as plt

from text_clustering import cluster_by_length

N_COUNT = 1


ds = load_dataset("SES-Lab-OTH/Academic-Text-arxiv-gpt-gemini")

ds_human = ds["train"].filter(lambda x: x["label"] == 0)

human_texts = ds_human.select(range(500))["text"]

ds_ai = ds["train"].filter(lambda x: x["label"] == 1)

ai_texts = ds_ai.select(range(500))["text"]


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


def dict_frequency_to_perecntage(dict_freq):
    dict_perc = dict_freq.copy()
    for key in dict_freq:
        total = 0
        for value in dict_freq[key]:
            total += dict_freq[key][value]
        for value in dict_freq[key]:
            dict_perc[key][value] = dict_freq[key][value] / total

    return dict_perc


'''
saves the dictionary to a file
'''


def save_dict(data, data_path):
    with open(data_path, 'wb') as fp:
        pickle.dump(data, fp)


'''
unsaves the dictionary from a file
'''


def unsave_dict(data_path):
    with open(data_path, 'rb') as fp:
        return pickle.load(fp)

    return 0


'''
gives the percentage chance of the next word appearing given the current state
'''


def check_percent(transition_list, state, next_word):
    if state in transition_list:
        if next_word in transition_list[state]:
            return transition_list[state][next_word]
        else:
            return 0.0
    else:
        return 0.0


def score_text(text, ngram_dict):
    total_transitions = 0
    score = 0

    for i in range(len(text) - 1):
        score += check_percent(ngram_dict, tuple(text[i:i + N_COUNT]), text[i+N_COUNT])
        total_transitions += 1

    return score / total_transitions


def test_scores(textlist, ngram_dict, path):
    scores = []

    for text in textlist:
        filepath = Path(path + text)
        words = tokenize(test_read(filepath))
        scores.append(score_text(words, ngram_dict))

    return scores


def test_scores_list(textlist, ngram_dict):
    scores = []

    for text in textlist:
        words = tokenize(text)
        scores.append(score_text(words, ngram_dict))

    return scores


def test_scores_list_length(textlist, ngram_dict):
    scores = []

    for text in textlist:
        words = tokenize(text)
        scores.append((score_text(words, ngram_dict), len(words)))

    return scores


def plot_scores(scores, save, model):
    plt.hist(scores, bins=20, alpha=0.5,
             label=model, edgecolor="black")

    plt.xlabel("AI probability score")
    plt.ylabel("Frequency")
    plt.title("Comparison of AI probability scores")

    plt.legend()

    output_dir = "results"
    plt.savefig(
        output_dir + "/" + save + ".png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


def plot_scores_nosave(scores, model):
    plt.hist(scores, bins=20, alpha=0.5,
             label=model, edgecolor="black")

    plt.xlabel("AI probability score")
    plt.ylabel("Frequency")
    plt.title("Comparison of AI probability scores")
    plt.legend()
    plt.show()
    plt.close()


def plot_scores_length(scores, save, model):
    cosine_scores = [x[0] for x in scores]
    text_lengths = [x[1] for x in scores]

    plt.scatter(cosine_scores, text_lengths)

    plt.xlabel("Similarity score")
    plt.ylabel("Text length")
    plt.title("Similarity score vs. text length of " + model)

    output_dir = "results"
    plt.savefig(
        output_dir + "/" + save + ".png",
        dpi=300,
        bbox_inches="tight"
       )
    plt.close()


def plot_scores_length_nosave(scores, model):
    cosine_scores = [x[0] for x in scores]
    text_lengths = [x[1] for x in scores]

    plt.scatter(cosine_scores, text_lengths)

    plt.xlabel("Similarity score")
    plt.ylabel("Text length")
    plt.title("Similarity score vs. text length of " + model)
    plt.show()
    plt.close()


if __name__ == "__main__":

    '''
    claude_scores = test_scores(filenames_test_claude,
                                unsave_dict("../../src/ngram_counting/ngram_dictionaries/claude_dict_perc.pkl"),
                                folder_test_claude_name)

    gemini_scores = test_scores(filenames_test_gemini,
                                unsave_dict("../../src/ngram_counting/ngram_dictionaries/gemini_dict_perc.pkl"),
                                folder_test_gemini_name)

    gpt_scores = test_scores(filenames_test_gpt4o,
                                unsave_dict("../../src/ngram_counting/ngram_dictionaries/gpt_dict_perc.pkl"),
                                folder_test_gpt4o_name)

    '''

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

    folder_test_claude_name = "../../data/raw/intel_peer_review/test/claude/"
    folder_test_claude = Path("../../data/raw/intel_peer_review/test/claude")
    filenames_test_claude = [file.name for file in folder_test_claude.iterdir()]

    folder_test_gemini_name = "../../data/raw/intel_peer_review/test/gemini/"
    folder_test_gemini = Path("../../data/raw/intel_peer_review/test/gemini")
    filenames_test_gemini = [file.name for file in folder_test_gemini.iterdir()]

    folder_test_gpt4o_name = "../../data/raw/intel_peer_review/test/gpt4o/"
    folder_test_gpt4o = Path("../../data/raw/intel_peer_review/test/gpt4o")
    filenames_test_gpt4o = [file.name for file in folder_test_gpt4o.iterdir()]

    claude_scores = test_scores_list_length(ai_texts, unsave_dict("../../src/ngram_counting/ngram_dictionaries/claude_dict_perc.pkl"))
    gemini_scores = test_scores_list_length(ai_texts, unsave_dict("../../src/ngram_counting/ngram_dictionaries/gemini_dict_perc.pkl"))
    gpt_scores = test_scores_list_length(ai_texts, unsave_dict("../../src/ngram_counting/ngram_dictionaries/gpt_dict_perc.pkl"))

    plot_scores_length(claude_scores, "Plot_scores_N1_Claude_ai_vs_length", "Claude dict on ai text")
    plot_scores_length(gemini_scores, "Plot_scores_N1_Gemini_ai_vs_length", "Gemini dict on ai text")
    plot_scores_length(gpt_scores, "Plot_scores_N1_Gpt_ai_vs_length", "Gpt dict on ai text")

    texts = list(human_texts) + list(ai_texts)
    labels = [0] * len(human_texts) + [1] * len(ai_texts)

    results = cluster_by_length(texts, true_labels=labels)
    for length, r in results.items():
        print(length or "full", len(r["indices"]), round(r["ari"], 3))
