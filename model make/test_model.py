import spacy

# Load model dari folder yang sudah kamu simpan
nlp = spacy.load("./ner_rule_model")

# Coba uji model
text = "Gula 20g, Karbohidrat Total 15g, Lemak Jenuh 2.5 g, Lemak Total 2.5g, Protein 1g"
doc = nlp(text)

for ent in doc.ents:
    print(ent.text, ent.label_)
