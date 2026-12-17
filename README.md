# Spam Message Detector (Text Classification)

A text classification project that identifies SMS messages as **ham** (not spam) or **spam** using basic natural language processing (`TfidfVectorizer`), **Multinomial Naive Bayes**, and **Logistic Regression**.

## Dataset Source
- **Dataset:** SMS Spam Collection Data Set
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Total Messages:** 5,572 (`4,825` ham / `747` spam)
- **Class Distribution:** `86.59%` ham and `13.41%` spam (80/20 stratified split: `4,457` training samples, `1,115` test samples)

## Why Accuracy Alone Is Misleading
Because `ham` makes up **86.59%** of the dataset and `spam` makes up only **13.41%**, a dummy classifier that predicts `"ham"` for every single message would achieve **86.59% accuracy** while catching **0% of spam**. Evaluating **precision**, **recall**, and **F1-score** specifically for the `spam` class shows how effectively the model catches unwanted messages without misclassifying legitimate ones.

## Preprocessing & Feature Engineering
1. Lowercased text, stripped punctuation, normalized whitespace, and inspected top token frequencies per class.
2. Split the data using an 80/20 stratified train/test split (`random_state=42`).
3. Fitted `TfidfVectorizer(stop_words="english")` **only on the training split** (`X_train`) to prevent data leakage, then transformed `X_test`.

## Model Performance (Spam Class)

| Model | Overall Accuracy | Spam Precision | Spam Recall | Spam F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes | 0.9632 | 1.0000 | 0.7248 | 0.8405 |
| Logistic Regression | 0.9650 | 1.0000 | 0.7383 | 0.8494 |

## Error Analysis (5 Misclassified Examples)
Using Multinomial Naive Bayes on the test set (`41` total errors out of `1,115` messages), here are 5 misclassified examples and why they occurred:

1. **Message:** *"You are now unsubscribed all services. Get tons of sexy babes or hunks straight to your phone! go to http://gotbabes.co.uk . No subscriptions."*  
   - **True:** `spam` | **Predicted:** `ham`  
   - **Why:** Phrases like *"unsubscribed"* and *"No subscriptions"* overlap with ordinary opt-out or account messages, diluting spam token weights in unigram TF-IDF.

2. **Message:** *"FreeMsg Hey there darling it's been 3 week's now and no word back! I'd like some fun you up for it still? Tb ok! XxX std chgs to send, £1.50 to rcv"*  
   - **True:** `spam` | **Predicted:** `ham`  
   - **Why:** Heavily conversational phrasing (*"Hey there darling"*, *"3 week's now"*, *"no word back"*) mimics casual `ham` messages, while shorthand (`"chgs"`, `"rcv"`) weakens standard spam signals.

3. **Message:** *"Guess what! Somebody you know secretly fancies you! Wanna find out who it is? Give us a call on 09065394514 From Landline DATEBox1282EssexCM61XN 150p/min 18"*  
   - **True:** `spam` | **Predicted:** `ham`  
   - **Why:** The opening hook reads like gossip from a friend (*"Guess what! Somebody you know secretly fancies you!"*), and the premium-rate/location string is split into uncommon tokens.

4. **Message:** *"Dear Voucher Holder 2 claim your 1st class airport lounge passes when using Your holiday voucher call 08704439680. When booking quote 1st class x 2"*  
   - **True:** `spam` | **Predicted:** `ham`  
   - **Why:** Terms like *"holiday"*, *"booking"*, and *"quote"* also appear in normal travel or everyday messages, while the phone number has low training frequency.

5. **Message:** *"Talk sexy!! Make new friends or fall in love in the worlds most discreet text dating service. Just text VIP to 83110 and see who you could meet."*  
   - **True:** `spam` | **Predicted:** `ham`  
   - **Why:** Words such as *"friends"*, *"love"*, *"text"*, and *"meet"* frequently appear in benign `ham` conversations, outweighing the spam cues in unigram counts.

## Custom `predict(message)` Tests
Tested on 3 synthetic messages (no real phone numbers or others' messages):

- `"Hey, are we still meeting at the lab around 3 PM to review the slides?"` → **HAM** (confidence: `97.70%`)
- `"URGENT! Claim your FREE gift pass today. Reply CLAIM now before midnight!"` → **SPAM** (confidence: `79.29%`)
- `"Your order has been dispatched and is scheduled to arrive tomorrow evening."` → **HAM** (confidence: `90.07%`)
