# İkinci görüş ve inceleme önceliklendirme taraması

**27 Kasım 2026 · Mine’nin ortak literatür matrisi için Alperen’in katkısı**

2016–2026 aralığında PubMed, konferans yayın sayfaları ve açık ön baskılarda ön tarama yapıldı. Arama terimleri `cardiotocography/CTG`, `second opinion/second review`, `interobserver disagreement`, `learning to defer` ve `workload/budget` idi. Doğrudan görüş ayrılığı tahmini, ikinci yorumun klinik iş akışındaki yeri ve sınırlı inceleme kapasitesi ölçütleriyle aşağıdaki çalışmalar seçildi.

| Çalışma | Veri ve yöntem | Fırat CTG için karşılığı |
| --- | --- | --- |
| Raghu ve ark. (2019) | Tıbbi görüntülemede uzman görüş ayrılığını doğrudan tahmin etmeyi sınıflandırıcının belirsizliğinden türetilen sıralamayla karşılaştırıyor. | En yakın yöntemsel öncül. Doğrudan ayrılık sıralaması ile model belirsizliği sıralamasını karşılaştırma fikrini destekliyor. Uygulama alanı tıbbi görüntüleme. [ICML](https://proceedings.mlr.press/v97/raghu19a.html) |
| Raghu ve ark. (2019) | İnsan emeği sınırlıyken hangi örneklerin insana ayrılacağını bir optimizasyon problemi olarak inceliyor. | İnceleme kapasitesi değiştikçe stratejileri karşılaştırmak için yöntemsel dayanak. Amaç insan ve modelin ortak görev performansı. [Ön baskı](https://arxiv.org/abs/1903.12220) |
| Mozannar ve Sontag (2020) | Modelin karar vermesi veya kararı bir insana bırakması için yöntem geliştiriyor. | İnsana yönlendirme için temel kaynak. Hedef uzman doğruluğuna göre karar yönlendirme. [ICML](https://proceedings.mlr.press/v119/mozannar20b.html) |
| Alves ve ark. (2024) | Uzman başına iş yükü kısıtlarıyla çoklu uzmana yönlendirme. Dolandırıcılık deneylerinde sentetik uzmanlar kullanılıyor. | Kapasite kısıtını açıkça modelliyor. Bizim ölçütümüz, belirli sayıda CTG segmenti seçildiğinde yüksek ayrılık taşıyanların ne kadarının yakalandığı. [TMLR](https://openreview.net/pdf?id=TAvGZm2Rqb) |
| DeSalvo ve ark. (2025) | Eğitim sırasında uzman sorgusu maliyetini sınırlayan çoklu uzman yönlendirme yöntemleri. | Bütçenin hangi aşamada kullanıldığını belirtmek önemli. Bu çalışmada eğitimdeki uzman sorguları, Fırat projesinde testteki ikinci inceleme kapasitesi ölçülüyor. [Ön baskı](https://arxiv.org/abs/2510.26706) |
| INFANT Collaborative Group (2017) | Doğum sırasında CTG yorumlamasına bilgisayarlı karar desteği eklenmesini yeni doğan sonuçları üzerinden değerlendiren randomize çalışma. | CTG karar desteği için klinik bağlam. Araştırma sorusu ve sonuç ölçütü, puan ayrılığına göre kayıt sıralamadan farklı. [PubMed](https://pubmed.ncbi.nlm.nih.gov/28341515/) |
| *Cardiotocography in practice* (2023) | Nitel çalışmada sağlık çalışanları, meslektaşla birlikte CTG değerlendirme ve ikinci görüş alma deneyimlerini aktarıyor. | İkinci görüşün iş akışındaki yerini gösteriyor. İnceleme önceliği için bir model veya bütçe eğrisi içermiyor. [BMJ Open](https://doi.org/10.1136/bmjopen-2022-068162) |
| *Large-scale analysis of interobserver agreement* (2024) | Çevrimiçi bir araçla doğum sırasındaki CTG yorumlarında gözlemciler arası uyumu inceliyor. | CTG’de ayrışmayı ölçmek için bağlam. Çalışmanın odağı yorum uyumunun ölçülmesi. [Makale](https://pmc.ncbi.nlm.nih.gov/articles/PMC10865637/) |

## Yenilik notuna katkı

Doğrudan uzman ayrılığı tahmini ve kapasite kısıtlı yönlendirme literatürde ayrı ayrı ele alınıyor. Fırat projesinin araştıracağı soru, üç sürekli uzman puanı arasındaki ayrılığın CTG sinyalinden tahmin edilmesiyle, kaynak kaydına göre ayrılmış test katlarında, %5–%50 ikinci inceleme bütçesinde kaç yüksek ayrılıklı segmentin yakalanabildiği. Hazır veri paketi benchmark’ı `doctoravg` tahmin ediyor. Bu projede puan ortalaması ve puan ayrılığı ayrı hedefler.

Ön taramada hem bu CTG ayrılık hedefini hem de ikinci inceleme bütçesi deneyini birlikte kullanan bir yayın görülmedi. Bu gözlem, Mine’nin ortak taramasında kontrol edilecek. Doğrudan eşleşme bulunursa yayının hedefi, doğrulama grubu ve bütçe ölçütleri karşılaştırılıp danışmana iletilecek.
