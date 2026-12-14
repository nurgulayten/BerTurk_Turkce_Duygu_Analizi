# BERTurk ile Türkçe Duygu Analizi

Türkçe cümleleri **Negatif**, **Nötr** ve **Pozitif** olarak sınıflandıran bir modelin uçtan uca eğitildiği, adım adım açıklamalı bir Jupyter/Colab defteri. Türkçe için önceden eğitilmiş **BERTurk** (`dbmdz/bert-base-turkish-cased`) modeli, Hugging Face `transformers` ile duygu sınıflandırması için ince ayar (fine-tuning) yapılarak kullanılıyor.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nurgulayten/BerTurk_Turkce_Duygu_Analizi_Demo/blob/main/BERTurk_Turkce_Duygu_Analizi_Demo.ipynb)

---

## Sonuçlar

6.000 cümlelik ve eğitim sırasında hiç kullanılmamış test seti üzerinde:

| Metrik | Değer |
|--------|-------|
| Accuracy | **%96,40** |
| Macro-F1 | **%93,52** |
| Weighted-F1 | %96,38 |
| Test kaybı | 0,1818 |

Sınıf bazında:

| Sınıf | Precision | Recall | F1 | Örnek sayısı |
|-------|:---------:|:------:|:--:|:------------:|
| Negatif | 0,855 | 0,827 | 0,841 | 677 |
| Nötr | 0,998 | 0,999 | 0,998 | 2.157 |
| Pozitif | 0,964 | 0,969 | 0,966 | 3.166 |

Kaynağa göre test doğruluğu:

| Kaynak | Örnek | Doğruluk |
|--------|:-----:|:--------:|
| `wiki` | 2.154 | %99,91 |
| `urun_yorumlari` | 2.842 | %96,13 |
| `HUMIR` | 753 | %91,63 |
| `magaza_yorumlari` | 102 | %87,25 |
| `tweet-pn` | 146 | %80,82 |

Eğitim, Google Colab'da **Tesla T4** GPU üzerinde yaklaşık **11 dakika** sürdü. En sık yapılan hata, negatif cümlelerin pozitif olarak tahmin edilmesi (negatif sınıfın %16,8'i).

---

## Defterin içeriği

1. **Giriş:** Duygu analizi, Türkçenin zorlukları (sondan eklemeli yapı, olumsuzluk eki, alay), BERT ve BERTurk
2. **Kurulum ve ayarlar:** Kütüphaneler, GPU kontrolü, hiperparametreler
3. **Veri seti:** Yükleme, temizleme, sınıf dağılımı, cümle uzunlukları, kaynak–duygu ilişkisi
4. **Tokenizasyon:** WordPiece, `[CLS]`/`[SEP]`, attention mask; BERTurk ile çok dilli BERT tokenizer'ının karşılaştırması (kelime başına 1,48 parçaya karşı 2,29 parça); `MAX_LENGTH` seçimi
5. **Model:** Sınıflandırma başlığının eklenmesi, parametre dağılımı (~110,6 milyon parametre)
6. **Eğitim:** Hugging Face `Trainer`, dinamik padding, fp16
7. **Değerlendirme:** Genel ve sınıf bazlı metrikler, karışıklık matrisi, güven skoru dağılımı, kaynağa göre doğruluk, en emin yapılan hatalar
8. **Kendi cümlelerinizle deneme:** `predict_sentiment()` fonksiyonu ve zor örnekler (alay, karışık duygu, olumsuzlama, argo)
9. **Özet, terimler sözlüğü, sık sorulan sorular ve sınırlılıklar**

---

## Model ve veri

| | |
|---|---|
| **Model** | [`dbmdz/bert-base-turkish-cased`](https://huggingface.co/dbmdz/bert-base-turkish-cased) (BERT-base: 12 katman, 768 gizli boyut, 12 dikkat kafası, 32 bin parçalık sözlük) |
| **Veri seti** | [`winvoker/turkish-sentiment-analysis-dataset`](https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset) (ürün yorumları, tweetler, film yorumları, Vikipedi cümleleri) |
| **Kullanılan alt küme** | 24.000 eğitim / 2.000 doğrulama / 6.000 test (sabit seed ile rastgele seçildi) |

### Hiperparametreler

| Parametre | Değer |
|-----------|-------|
| `MAX_LENGTH` | 256 token |
| Epoch | 4 |
| Batch boyutu | 32 |
| Öğrenme hızı | 3e-5 |
| Optimizatör | AdamW (weight decay 0,01) |
| LR zamanlayıcı | Doğrusal azalma |
| Karma hassasiyet | fp16 (GPU varsa) |
| Seed | 42 |

Süreyi kısaltmak için `N_TRAIN` ve `EPOCHS` değerleri küçültülebilir (örneğin 8000 ve 1).

---

## Çalıştırma

### Google Colab (önerilen)

1. Yukarıdaki **Open in Colab** rozetine tıklayın.
2. `Runtime > Change runtime type > T4 GPU` seçin.
3. `Runtime > Run all` ile tüm hücreleri çalıştırın.

Model ve veri seti Hugging Face'ten otomatik indirilir; ek bir dosya gerekmez.

### Yerel ortam

CUDA destekli bir GPU önerilir; CPU ile eğitim çok yavaş olur.

```bash
git clone https://github.com/nurgulayten/BerTurk_Turkce_Duygu_Analizi_Demo.git
cd REPO_ADI
pip install torch transformers datasets accelerate scikit-learn pandas matplotlib jupyter
jupyter notebook BERTurk_Turkce_Duygu_Analizi_Demo.ipynb
```

Defter şu sürümlerle test edildi: PyTorch 2.11, Transformers 5.20, Datasets 5.1.

---

## Örnek kullanım

Eğitim bittikten sonra defterdeki fonksiyonla herhangi bir cümle denenebilir:

```python
predict_sentiment("Abi bu telefon bomba, fiyat performans canavarı!")
```

```
Metin    : Abi bu telefon bomba, fiyat performans canavarı!
Tahmin   : Pozitif (güven: %99.65)
Olasılık : Negatif %0.35 | Nötr %0.00 | Pozitif %99.65
```

---

## Sınırlılıklar

- **Nötr sınıf Vikipedi kaynaklı.** Veri setindeki nötr örneklerin tamamına yakını Vikipedi'den geliyor. Nötr sınıftaki çok yüksek başarı, modelin "duygusuzluk" yerine ansiklopedik üslubu öğrenmesinden kaynaklanıyor olabilir; gerçek hayattaki nötr metinlerde (örneğin nötr bir tweet) performans daha düşük olabilir.
- **Alay ve karışık duygu.** Alaycı cümleler ve hem övgü hem şikâyet içeren cümleler modelin zorlandığı durumlardır; defterdeki örneklerde bu tür cümleler pozitif olarak tahmin edildi.
- **Alt küme ile eğitim.** Tam veri (~440 bin cümle) yerine 24 bin örnek kullanıldı.
- **256 token sınırı.** Uzun metinlerin sonu kesilir (bu veride cümlelerin yaklaşık %0,5'i).
- **Etiket gürültüsü ve alan kayması.** Toplu derlenmiş verilerde hatalı etiketler olabilir; eğitimdeki kaynakların dışındaki metin türlerinde performans düşebilir.

---

## Kaynaklar

- Stefan Schweter, *BERTurk – BERT models for Turkish*: https://github.com/stefan-it/turkish-bert
- Devlin vd., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (2018): https://arxiv.org/abs/1810.04805
- Hugging Face Transformers: https://huggingface.co/docs/transformers

Model ve veri setinin lisans koşulları için ilgili Hugging Face sayfalarına bakınız.
