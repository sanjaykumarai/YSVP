/**
 * ml_engine.js
 * ------------
 * Pure JavaScript inference engine mirroring scikit-learn's trained
 * ColumnTransformer + RandomForestClassifier + LogisticRegression pipelines.
 * Loads model/model_weights.json so the app runs 100% client-side (including
 * on GitHub Pages) with exact parity to utils/model_training.py.
 */

(function (global) {
  "use strict";

  const KEYWORD_STOPS = new Set([
    "the", "a", "an", "and", "or", "in", "of", "to", "for",
    "my", "is", "it", "its", "i", "how", "why", "what", "with",
  ]);

  function cleanText(text) {
    if (text === null || text === undefined) return "";
    return String(text)
      .toLowerCase()
      .replace(/[^\p{L}\p{N}_]/gu, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function keywordMatchScore(title, tags) {
    const titleTokens = String(title || "").toLowerCase().trim().split(/\s+/).filter(Boolean);
    const titleWords = new Set(titleTokens.filter((w) => !KEYWORD_STOPS.has(w)));
    if (titleWords.size === 0) return 0.0;

    const tagTokens = String(tags || "")
      .toLowerCase()
      .replace(/,/g, " ")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    const tagWords = new Set(tagTokens);

    let overlap = 0;
    for (const w of titleWords) {
      if (tagWords.has(w)) overlap += 1;
    }
    return Math.round((overlap / titleWords.size) * 1000) / 1000;
  }

  class BrowserMLEngine {
    constructor(weights) {
      this.weights = weights;
      this.stopWords = new Set(weights.tfidf.stopWords);
      this.vocab = weights.tfidf.vocab;
      this.idf = weights.tfidf.idf;
      this.vocabSize = this.idf.length;

      this.catGroups = weights.cat.categories;
      this.catSize = this.catGroups.reduce((acc, g) => acc + g.length, 0);

      this.numMean = weights.num.mean;
      this.numScale = weights.num.scale;
      this.numSize = this.numMean.length;

      this.totalFeatures = this.vocabSize + this.catSize + this.numSize;
    }

    /**
     * Exact replica of scikit-learn TfidfVectorizer(
     *   max_features=3000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True
     * )
     */
    _transformTfidf(textCombined, outVector) {
      const rawTokens = textCombined.match(/[\p{L}\p{N}_]{2,}/gu) || [];
      const tokens = rawTokens.filter((t) => !this.stopWords.has(t));

      const counts = new Map();
      for (let i = 0; i < tokens.length; i += 1) {
        const unigram = tokens[i];
        if (Object.prototype.hasOwnProperty.call(this.vocab, unigram)) {
          const idx = this.vocab[unigram];
          counts.set(idx, (counts.get(idx) || 0) + 1);
        }
        if (i + 1 < tokens.length) {
          const bigram = tokens[i] + " " + tokens[i + 1];
          if (Object.prototype.hasOwnProperty.call(this.vocab, bigram)) {
            const idx = this.vocab[bigram];
            counts.set(idx, (counts.get(idx) || 0) + 1);
          }
        }
      }

      let normSq = 0;
      const weighted = [];
      for (const [idx, tf] of counts.entries()) {
        const val = (1.0 + Math.log(tf)) * this.idf[idx];
        weighted.push([idx, val]);
        normSq += val * val;
      }

      if (normSq > 0) {
        const norm = Math.sqrt(normSq);
        for (const [idx, val] of weighted) {
          outVector[idx] = val / norm;
        }
      }
    }

    _buildFeatureVector(inputs) {
      const vec = new Float64Array(this.totalFeatures);

      const textCombined =
        cleanText(inputs.title || "") +
        " " +
        cleanText(inputs.description || "") +
        " " +
        cleanText(inputs.tags || "");

      this._transformTfidf(textCombined, vec);

      // OneHotEncoder for [category, upload_day]
      let offset = this.vocabSize;
      const catValues = [String(inputs.category || "Entertainment"), String(inputs.upload_day || "Monday")];
      for (let g = 0; g < this.catGroups.length; g += 1) {
        const group = this.catGroups[g];
        const idxInGroup = group.indexOf(catValues[g]);
        if (idxInGroup !== -1) {
          vec[offset + idxInGroup] = 1.0;
        }
        offset += group.length;
      }

      // Numeric feature assembly matching utils/model_training.py::predict()
      const titleStr = String(inputs.title || "");
      const tagsStr = String(inputs.tags || "");
      const titleLength = titleStr.length;
      const numTags = tagsStr ? tagsStr.split(",").length : 0;
      const kwMatch = keywordMatchScore(titleStr, tagsStr);

      const avgViewsHist = Number(inputs.avg_views_hist ?? 1);
      const avgLikes = Number(inputs.avg_likes ?? 0);
      const avgComments = Number(inputs.avg_comments ?? 0);
      const likeViewRatio = Math.round((avgLikes / Math.max(avgViewsHist, 1)) * 100000) / 100000;
      const commentViewRatio = Math.round((avgComments / Math.max(avgViewsHist, 1)) * 100000) / 100000;

      const rawNumeric = [
        Number(inputs.duration ?? 600),
        Number(inputs.upload_hour ?? 12),
        Number(inputs.subscribers ?? 1000),
        Number(inputs.channel_views ?? 10000),
        Number(inputs.num_videos ?? 10),
        Number(inputs.channel_age_days ?? 365),
        avgLikes,
        avgComments,
        avgViewsHist,
        likeViewRatio,
        commentViewRatio,
        Number(inputs.brightness_score ?? 0.5),
        inputs.has_face ? 1 : 0,
        inputs.has_text_thumbnail ? 1 : 0,
        titleLength,
        numTags,
        kwMatch,
        inputs.is_trending ? 1 : 0,
        inputs.is_seasonal ? 1 : 0,
      ];

      for (let i = 0; i < this.numSize; i += 1) {
        const scale = this.numScale[i] || 1.0;
        vec[offset + i] = (rawNumeric[i] - this.numMean[i]) / scale;
      }

      return vec;
    }

    _predictRandomForest(xVec) {
      const { classes, trees } = this.weights.rf;
      const nClasses = classes.length;
      const nTrees = trees.length;
      const avgProba = new Float64Array(nClasses);

      // sklearn DecisionTree casts features to float32 before threshold comparisons
      const xF32 = new Float32Array(xVec.length);
      for (let i = 0; i < xVec.length; i += 1) {
        xF32[i] = xVec[i];
      }

      for (let t = 0; t < nTrees; t += 1) {
        const tree = trees[t];
        let node = 0;
        while (tree.l[node] !== -1) {
          const feat = tree.f[node];
          node = xF32[feat] <= tree.t[node] ? tree.l[node] : tree.r[node];
        }
        const leafProbs = tree.p[String(node)];
        for (let c = 0; c < nClasses; c += 1) {
          avgProba[c] += leafProbs[c];
        }
      }

      const probaMap = {};
      let bestLabel = classes[0];
      let bestProb = -1;
      for (let c = 0; c < nClasses; c += 1) {
        const p = avgProba[c] / nTrees;
        probaMap[classes[c]] = p;
        if (p > bestProb) {
          bestProb = p;
          bestLabel = classes[c];
        }
      }
      return { label: bestLabel, proba: probaMap };
    }

    _predictLogisticRegression(xVec) {
      const { classes, coef, intercept } = this.weights.lr;
      const nClasses = classes.length;
      const logits = new Float64Array(nClasses);

      let maxLogit = -Infinity;
      for (let c = 0; c < nClasses; c += 1) {
        const row = coef[c];
        let z = intercept[c];
        for (let j = 0; j < xVec.length; j += 1) {
          const xj = xVec[j];
          if (xj !== 0) {
            z += row[j] * xj;
          }
        }
        logits[c] = z;
        if (z > maxLogit) maxLogit = z;
      }

      let expSum = 0;
      const exps = new Float64Array(nClasses);
      for (let c = 0; c < nClasses; c += 1) {
        const e = Math.exp(logits[c] - maxLogit);
        exps[c] = e;
        expSum += e;
      }

      const probaMap = {};
      let bestLabel = classes[0];
      let bestProb = -1;
      for (let c = 0; c < nClasses; c += 1) {
        const p = exps[c] / expSum;
        probaMap[classes[c]] = p;
        if (p > bestProb) {
          bestProb = p;
          bestLabel = classes[c];
        }
      }
      return { label: bestLabel, proba: probaMap };
    }

    predictAll(inputs) {
      const xVec = this._buildFeatureVector(inputs);
      return {
        rf: this._predictRandomForest(xVec),
        lr: this._predictLogisticRegression(xVec),
        featureImportances: this.weights.featureImportances || [],
      };
    }
  }

  global.YVSP = {
    cleanText,
    keywordMatchScore,
    BrowserMLEngine,
  };
})(window);
