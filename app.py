"""SummarizeAI — Automatic Text Summarizer using Word2Vec + LSTM + NADAM"""
import os, re, math, tempfile
import numpy as np
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from gensim.models import Word2Vec
from PyPDF2 import PdfReader
from docx import Document as DocxDocument
from pptx import Presentation
from openpyxl import load_workbook

for pkg in ['punkt_tab','stopwords','averaged_perceptron_tagger_eng','maxent_ne_chunker_tab','words']:
    try: nltk.data.find(pkg)
    except LookupError: nltk.download(pkg, quiet=True)

base_dir = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=base_dir)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
ALLOWED = {'pdf','docx','doc','txt','pptx','xlsx','csv','rtf'}

# ── FILE PARSING ──
def extract_text(filepath, filename):
    ext = filename.rsplit('.',1)[1].lower()
    if ext == 'pdf':
        return '\n'.join(p.extract_text() or '' for p in PdfReader(filepath).pages)
    elif ext in ('docx','doc'):
        doc = DocxDocument(filepath)
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for t in doc.tables:
            for r in t.rows:
                row = ' '.join(c.text.strip() for c in r.cells if c.text.strip())
                if row: parts.append(row)
        return '\n'.join(parts)
    elif ext == 'pptx':
        prs = Presentation(filepath)
        return '\n'.join(p.text for s in prs.slides for sh in s.shapes if sh.has_text_frame for p in sh.text_frame.paragraphs if p.text.strip())
    elif ext == 'xlsx':
        wb = load_workbook(filepath, data_only=True)
        return '\n'.join(' '.join(str(c) for c in r if c) for ws in wb.sheetnames for r in wb[ws].iter_rows(values_only=True) if any(c for c in r))
    else:
        for enc in ['utf-8','latin-1','cp1252']:
            try:
                with open(filepath,'r',encoding=enc) as f: return f.read()
            except: continue
        with open(filepath,'r',errors='ignore') as f: return f.read()

# ── PRE-PROCESSING: Noise Removal, Sentence Segmentation, Punctuation Removal,
#    Word Tokenization, Stop-Word Removal, Stemming ──
class PreProcessor:
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stops = set(stopwords.words('english'))

    def run(self, text):
        # 1. Noise Removal — strip markdown headers, HTML, URLs, emails, special chars
        text = re.sub(r'#{1,6}\s*.*?(?:\n|$)', ' ', text)          # markdown headers
        text = re.sub(r'\*{1,3}|_{1,3}|`{1,3}', '', text)         # markdown formatting
        text = re.sub(r'^\s*[-*+]\s+', '', text, flags=re.M)      # markdown lists
        text = re.sub(r'<[^>]+>', '', text)                         # HTML tags
        text = re.sub(r'https?://\S+|www\.\S+', '', text)          # URLs
        text = re.sub(r'\S+@\S+\.\S+', '', text)                   # emails
        text = re.sub(r'[^\w\s.,!?;:\'\"-]', ' ', text)           # special chars
        text = re.sub(r'\s+', ' ', text).strip()                    # extra whitespace

        # 2. Sentence Segmentation
        sents = [s.strip() for s in sent_tokenize(text) if len(s.strip().split()) >= 4]
        if not sents: return [], []

        # 3-4, 6-7: For each sentence: Punctuation Removal → Tokenize → Stop-words → Stemming
        processed = []
        for s in sents:
            tokens = word_tokenize(re.sub(r'[^\w\s]', '', s.lower()))
            tokens = [self.stemmer.stem(t) for t in tokens if t not in self.stops and len(t) > 1]
            processed.append(tokens)
        return sents, processed

# ── PROCESSING: Word2Vec → LSTM → LSTM Representation ──
class LSTMCell:
    """LSTM cell with forget/input/output gates (pure NumPy)"""
    def __init__(self, inp, hid):
        s = 1.0 / math.sqrt(inp + hid); c = inp + hid
        self.Wf = np.random.randn(hid, c) * s; self.bf = np.ones((hid, 1)) * 0.5
        self.Wi = np.random.randn(hid, c) * s; self.bi = np.zeros((hid, 1))
        self.Wc = np.random.randn(hid, c) * s; self.bc = np.zeros((hid, 1))
        self.Wo = np.random.randn(hid, c) * s; self.bo = np.zeros((hid, 1))
        self.hid = hid

    def forward(self, x, h, c):
        z = np.vstack([h, x])
        sig = lambda v: 1.0 / (1.0 + np.exp(-np.clip(v, -500, 500)))
        f = sig(self.Wf @ z + self.bf)
        i = sig(self.Wi @ z + self.bi)
        o = sig(self.Wo @ z + self.bo)
        ct = f * c + i * np.tanh(self.Wc @ z + self.bc)
        return o * np.tanh(ct), ct

class Processor:
    def __init__(self, vec=64, hid=48):
        self.vec, self.hid = vec, hid

    def run(self, processed):
        data = [s for s in processed if s]
        if not data: return [np.zeros(self.hid)] * len(processed)
        # Word2Vec: train embeddings on document words
        w2v = Word2Vec(data, vector_size=self.vec, window=5, min_count=1, sg=1, epochs=150, workers=1, seed=42)
        # LSTM: encode each sentence through LSTM gates
        lstm = LSTMCell(self.vec, self.hid)
        vecs = []
        for tokens in processed:
            h, c = np.zeros((self.hid, 1)), np.zeros((self.hid, 1))
            for w in tokens:
                x = w2v.wv[w].reshape(-1, 1) if w in w2v.wv else np.zeros((self.vec, 1))
                h, c = lstm.forward(x, h, c)
            vecs.append(h.flatten())
        return vecs

# ── POST-PROCESSING: NADAM Optimization → Sentence Ranking ──
class PostProcessor:
    @staticmethod
    def run(vecs, sents, ratio=0.3):
        if not vecs: return ""
        V = np.array(vecs)
        n = len(V)
        centroid = np.mean(V, axis=0)
        cn = np.linalg.norm(centroid) or 1e-10

        # Compute base scores from LSTM representations
        scores = np.zeros(n)
        for i in range(n):
            vi_norm = np.linalg.norm(V[i]) or 1e-10
            # Cosine similarity to document centroid
            cos_sim = np.dot(V[i], centroid) / (vi_norm * cn)
            # Position score (first & last sentences important)
            pos = 1.0 / (1.0 + 0.15 * min(i, n - 1 - i))
            # Length score (prefer medium-length sentences)
            wcount = len(sents[i].split())
            len_score = min(wcount / 20.0, 1.0) if wcount >= 5 else 0.3
            # Combined initial score
            scores[i] = cos_sim * 0.5 + pos * 0.3 + len_score * 0.2

        # NADAM Optimization — refine scores for coverage & diversity
        theta = scores.copy()
        m, v_ = np.zeros(n), np.zeros(n)
        b1, b2, lr, eps = 0.9, 0.999, 0.02, 1e-8

        for t in range(1, 80):
            grad = np.zeros(n)
            for i in range(n):
                vi_n = np.linalg.norm(V[i]) or 1e-10
                # Attraction: pull toward centroid
                attract = np.dot(V[i], centroid) / (vi_n * cn)
                # Repulsion: push away from already-top-scored similar sentences
                repel = 0
                for j in range(n):
                    if j != i and theta[j] > np.median(theta):
                        vj_n = np.linalg.norm(V[j]) or 1e-10
                        sim = np.dot(V[i], V[j]) / (vi_n * vj_n)
                        if sim > 0.8:  # Only repel very similar sentences
                            repel += sim * 0.15
                grad[i] = attract - repel - theta[i] * 0.005

            # NADAM update
            m = b1 * m + (1 - b1) * grad
            v_ = b2 * v_ + (1 - b2) * grad ** 2
            mh = m / (1 - b1 ** t)
            vh = v_ / (1 - b2 ** t)
            m_bar = (b1 * mh + (1 - b1) * grad) / (1 - b1 ** t)
            theta += lr * m_bar / (np.sqrt(vh) + eps)

        # Sentence Ranking — select top-K sentences
        k = max(2, min(int(n * ratio), n))
        top_indices = sorted(range(n), key=lambda i: theta[i], reverse=True)[:k]
        ordered = sorted(top_indices)
        selected = [sents[i] for i in ordered]
        scores_out = [round(float(theta[i]), 4) for i in ordered]
        return ' '.join(selected), selected, scores_out

# ── MAIN SUMMARIZER ──
class Summarizer:
    def __init__(self):
        self.pre = PreProcessor()
        self.proc = Processor()
        self.post = PostProcessor()

    def summarize(self, text, ratio=0.3):
        if not text or len(text.strip()) < 30:
            return {'success': False, 'error': 'Text too short. Provide at least a few sentences.', 'summary': ''}

        sents, processed = self.pre.run(text)

        if len(sents) < 2:
            s = sents[0] if sents else text.strip()
            return {'success': True, 'summary': s, 'sentences': [s], 'scores': [1.0],
                    'original_words': len(text.split()), 'summary_words': len(s.split()),
                    'compression': 0, 'total_sentences': len(sents), 'selected_sentences': len(sents),
                    'word_freq': [], 'avg_words_per_sent': len(s.split())}

        vecs = self.proc.run(processed)
        summary, sel_sents, scores = self.post.run(vecs, sents, ratio)

        # Word frequency for graphical/statistical views
        from collections import Counter
        all_words = []
        for tokens in processed:
            all_words.extend(tokens)
        freq = Counter(all_words).most_common(10)
        word_freq = [{'word': w, 'count': c} for w, c in freq]

        ow, sw = len(text.split()), len(summary.split())
        avg_wps = round(sum(len(s.split()) for s in sents) / len(sents), 1)

        return {'success': True, 'summary': summary, 'sentences': sel_sents, 'scores': scores,
                'original_words': ow, 'summary_words': sw,
                'compression': round((1 - sw / max(ow, 1)) * 100, 1),
                'total_sentences': len(sents), 'selected_sentences': len(sel_sents),
                'word_freq': word_freq, 'avg_words_per_sent': avg_wps}

summarizer = Summarizer()

@app.route('/')
def index(): return render_template('index.html')

@app.route('/summarize', methods=['POST'])
def summarize():
    try:
        text = None
        if 'file' in request.files:
            f = request.files['file']
            if f and f.filename:
                ext = f.filename.rsplit('.', 1)[1].lower() if '.' in f.filename else ''
                if ext not in ALLOWED:
                    return jsonify({'success': False, 'error': f'Unsupported format. Use: {", ".join(ALLOWED)}'}), 400
                with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{ext}') as tmp:
                    f.save(tmp.name); path = tmp.name
                try: text = extract_text(path, f.filename)
                finally: os.unlink(path)
        if text is None: text = request.form.get('text', '').strip()
        if not text: return jsonify({'success': False, 'error': 'No text or file provided.'}), 400
        ratio = max(0.1, min(0.7, float(request.form.get('ratio', 0.3))))
        return jsonify(summarizer.summarize(text, ratio))
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    print("\n  SummarizeAI — http://127.0.0.1:8080\n")
    app.run(debug=True, host='127.0.0.1', port=8080)
