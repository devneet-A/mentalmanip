Data Folder contains the CSV dataset used
src Folder contains the code used to train and test the data

The Train and Train Technique codes need to be run first 
1.Train: Trains on the data to detect Manipulative language, gives a Yes or No on test
2.Train Technique: Trains on the technique of manipulation used, gives the name of technique used if manipulation detected

Run Predict.py file which prompts to enter dialogue of person 1 and person 2 format. Pressing enter on an empty line gives the output





Detecting Mental Manipulation in Conversations: Replicating MentalManip in English

1. Introduction
Mental manipulation is the use of language to control or change what another person thinks or feels, for the speaker's own benefit. It is harder to detect than openly abusive language, because each sentence can look harmless and only the context reveals the intent. Wang et al. (2024) introduced MentalManip, a dataset of 4,000 annotated movie dialogues, and showed that current language models identify manipulation poorly.
This project has two goals: to replicate the paper's method with other models from Hugging Face, and then to extend it to other languages, starting with Hindi. This report covers the first stage, which is fine-tuning RoBERTa-base to detect manipulation in English and to identify the techniques used. RoBERTa-base is also used in the paper, so it shows whether my setup gives comparable results before new models are added.
2. Dataset
I used MentalManip_con, the version that keeps only the dialogues on which all three annotators agreed. It has 2,915 dialogues, of which 2,016 (69%) are manipulative and 899 are not. Following the authors' code, I shuffled the data with the same random seed (17) and split it 60/20/20, giving 1,749 training, 583 validation and 583 test dialogues. The test set has 399 manipulative and 184 non-manipulative dialogues.
3. Method
The main task is binary classification: given a dialogue, predict whether it is manipulative. I fine-tuned RoBERTa-base on the training set, cutting inputs at 512 tokens, on a laptop with an NVIDIA RTX 4060 GPU (8 GB). After each epoch the model was scored on the validation set. The best epoch was kept and scored once on the test set. 

The lower learning rate is meant to make fine-tuning more stable, and early stopping to limit overfitting. Run 2 used the authors' epochs, learning rate and warmup, with no early stopping. The best epoch was still chosen by macro F1.
I report accuracy and macro F1, and treat macro F1 as the main measure. Because 68% of the test dialogues are manipulative, a model that always answers "manipulative" reaches 0.684 accuracy without learning anything. Its macro F1, which gives both classes equal weight, is only 0.406.
I then trained a second RoBERTa-base model to name the manipulation techniques used in a dialogue, choosing from the paper's 11 types. It uses only the 1,748 dialogues that have a technique label, split into 1,048 training, 349 validation and 351 test dialogues. Training ran for up to 20 epochs with a learning rate of 5e-5, keeping the epoch with the best validation micro F1. A dialogue can have several techniques, so I report exact match (all 11 predictions correct), micro F1, which pools all predictions, and macro F1, which weights each technique equally.

Run 1 matches the paper's accuracy and has a slightly higher macro F1. It labels 447 of the 583 test dialogues correctly. Run 2 is lower on both measures, although its macro F1 is within 0.02 of the paper's.

From one run, my scores are close to the paper's. The model did best on Persuasion or Seduction (F1 0.654) and Intimidation (0.610), and worst on Evasion (0.087) and Playing Servant Role (0.000). Playing Servant Role has only 4 test dialogues, so its score says little.

5. Discussion
The setup reproduces the paper's RoBERTa-base result. Run 1 and the paper differ by 0.001 in accuracy and 0.033 in macro F1. Each setting was run only once, and on 583 dialogues the 95% margin of error for accuracy is about 0.03. These results therefore do not show that my settings are better than the authors'.
The model is weaker on harmless dialogues. Run 1 correctly identifies 82% of manipulative dialogues but only 65% of non-manipulative ones. One likely reason is that non-manipulative dialogues make up less than a third of the data. The paper reports a similar tendency in large language models: GPT-4 Turbo wrongly flagged 312 of the 899 non-manipulative dialogues.
The errors are balanced differently from the paper's. Run 1 has higher precision (0.836 against 0.786) and lower recall (0.820 against 0.904). It misses more manipulation, but is right more often when it flags a dialogue.
Run 2 differs mainly in missed manipulation. It handled non-manipulative dialogues about as well as run 1 (119 correct against 120) but missed 105 manipulative dialogues instead of 72.
Similar techniques are confused. In a demonstration with a slightly reworded test dialogue, the first model detected manipulation with a probability of 0.947, but the second named Brandishing Anger where the label is Intimidation. The speaker is both angry and threatening.
Subtle cases are still missed. As an informal check, I tried the run 1 model on five short made-up dialogues. It correctly labelled a conversation about lunch plans as not manipulative. It gave the same label to the other four, which I consider manipulative, with probabilities from 0.18 to 0.42. One of them was "If you really loved me, you would come. After all I've done for you, you always let me down" (0.38). Length may be one reason: only 41% of training dialogues of 20 words or fewer are manipulative, against 78% of those above 117 words.

6. Limitations and next steps
The data is English only and comes from movie scripts, so the results may not carry over to real conversations. The labels are also subjective: the paper reports moderate agreement between annotators (Fleiss' kappa 0.596). The remaining work is:
More models in English: test a chat model such as Qwen3-4B with zero-shot prompting, few-shot prompting and fine-tuning.
Repeated runs: repeat each setting with several random seeds to rule out chance.
Hindi: extend the task to Hindi, as outlined below.


Proposed plan for Hindi. No public Hindi dataset labelled for mental manipulation was found, so the data has to be created. The first step is to translate the MentalManip_con dialogues with IndicTrans2 (Gala et al., 2023), keeping the labels and the split so that results can be compared with English. A pilot of about 20 dialogues, read by a Hindi speaker, would show whether the manipulation survives translation. RoBERTa-base was trained on English, so a multilingual model such as Qwen3-4B is needed, tested on both the English and Hindi versions. Because translations may not reflect how people speak Hindi, about 200 original Hindi film scenes, labelled by three Hindi speakers, could form a second test set. All text should use one script, since Hindi film scripts are often typed in Roman letters.


References
Wang, Y., Yang, I., Hassanpour, S., and Vosoughi, S. (2024). MentalManip: A Dataset For Fine-grained Analysis of Mental Manipulation in Conversations. Proceedings of ACL 2024. aclanthology.org/2024.acl-long.206. Code and data: github.com/audreycs/MentalManip.
Liu, Y., et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.
Gala, J., et al. (2023). IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages. arXiv:2305.16307.

