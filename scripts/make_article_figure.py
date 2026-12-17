'''Recreate the article figure of the word effect (word vs cross-boundary
gain and P@10, HuBERT layer 9) from the main-model summaries.

usage: python scripts/make_article_figure.py [WORKSPACE]

WORKSPACE is the validation workspace holding
results/main/main_models_hubert_layer09_{mean,center}.json; it defaults to
lv_locations.workspace. Output: notes/assets/
article_word_cb_similarity_hubert_layer09.{pdf,png}.
'''
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lexicon_validation import lv_locations
from lexicon_validation import main_model_plots


def main(args):
    '''Plot the article figure and print the output path.'''
    workspace = Path(args[0]) if args else lv_locations.workspace
    main_model_plots.plot_article_similarity(workspace=workspace)
    name = 'article_word_cb_similarity_hubert_layer09'
    print(main_model_plots.ARTICLE_DIR / name)


if __name__ == '__main__':
    main(sys.argv[1:])
