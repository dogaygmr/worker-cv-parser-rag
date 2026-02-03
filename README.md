Bu proje **bir CV dosyasını (PDF/DOCX vb.) okuyup metne çeviriyor**, metni **parçalara (chunk)** bölüyor, her parça için **embedding** üretiyor ve sonra **GPT’ye “bu alanı çıkar”** diye tek tek sorarak CV’yi **standart bir JSON şemasına** dönüştürüyor. En sonda da **CV doluluk oranını (fill rate)** hesaplayıp yazdırıyor.


---

## Projenin Amacı

* CV dosyalarından (özellikle PDF) metin çıkarıp,
* Kişisel bilgiler, eğitim, deneyim, yetenekler, sertifikalar, diller, hobiler, ödüller, referanslar, projeler gibi alanları
* **Önceden tanımlı JSON şemalarına uygun** şekilde otomatik yapılandırmak.

---

## Çalışma Akışı (Pipeline)

1. **CV Okuma & Metin Çıkarma**

   * Önce `textract` ile dosyadan metin çıkarır.
   * Metin boş/başarısız ise **fallback** olarak `LlamaParse` kullanır.
   * Çıkan metin `clear_doc()` ile temizlenir:

     * kontrol karakterleri, `\xNN` escape’leri kaldırılır
     * gereksiz boşluklar normalize edilir

2. **Metni GPT ile Yazım Hatası Düzeltme**

   * `correct_text_with_gpt()` metni `gpt-4o-mini` ile **yazım/kelime hatalarına karşı düzeltir**.
   * Amaç: OCR/parse kaynaklı typo’ları azaltmak (daha doğru çıkarım).

3. **Chunk’lara Bölme**

   * `split_text()` ile CV metni küçük parçalara ayrılır.
   * Bu parçalar daha sonra arama / benzerlik seçimi için kullanılır.

4. **Embedding Üretme**

   * Seçilen modele göre embedding hesaplanır:

     * `"bert"` → `BertEmbeddings()`
     * `"labse"` → `LaBSEEmbeddings()`
   * Her chunk için embedding alınır (`chunk_embeddings`).

5. **Alan Alan GPT ile Bilgi Çıkarma (Retrieval + Extraction)**

   * `gpt_query.py` içinde her bölüm için ayrı prompt + şema var:

     * `ask_basics`, `ask_education`, `ask_work_experience`, `ask_skills`, …
   * Her bölüm için süreç:

     * Prompt embedding’i çıkarılır
     * Chunk embedding’leriyle **cosine similarity** hesaplanır
     * En alakalı **top 4 chunk** seçilir
     * Bu chunk’lar **context** olarak prompt’a eklenir
     * `query_resume()` ile GPT’den **şemaya uygun JSON** döndürmesi istenir

6. **JSON Temizleme & Parse**

   * `clean_gpt_response()` GPT’nin `json ` gibi code-block çıktılarını temizleyip `json.loads` ile parse eder.
   * Parse başarılı olursa `final_result["profile"]` içine ilgili alana yazılır.

7. **CV Doluluk Oranı (Fill Rate) Hesaplama**

   * `calculate_cv_fill_rate()` JSON içindeki alanların doluluk oranını hesaplar.
   * Bazı alanlar “değerlendirmeye dahil edilmez” (örn. cover_letter, hobbies, awards, urls vb.).
   * Sonuç `0.0 - 1.0` arası bir oran olarak döner.

8. **Çıktılar**

   * Konsola:

     * Düzeltilmiş CV metni
     * Final JSON (indentli)
     * Fill rate (%)
     * Toplam çalışma süresi (sn)

---

## gpt_query.py Ne Yapıyor?

* Her bölüm için **çıktı şemasını** (BASICS_SCHEMA, EDUCATION_SCHEMA vb.) tanımlıyor.
* CV dili `langdetect` ile tespit ediliyor:

  * Türkçe ise Türkçe prompt,
  * değilse İngilizce prompt kullanılıyor.
* `query_resume()` fonksiyonu:

  * sistem mesajında “cv parse expert” rolü veriyor
  * “sadece JSON üret, açıklama üretme, şemaya uy” kuralları koyuyor
  * modeli `gpt-4o-mini` ile çağırıp JSON çıktısı alıyor.

---
