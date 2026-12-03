# Astrava — প্রজেক্ট ডেমোনস্ট্রেশন ভিডিও স্ক্রিপ্ট (বাংলা ও ইংরেজি)

**মোট সময়:** ~৩ মিনিট (১৮০ সেকেন্ড)  
**সার্ভার লিংক:** `http://127.0.0.1:8000/` (`OFFLINE=1` মোডে সম্পূর্ণ অফলাইন)  
**রেকর্ডিং টিপস:** ভিডিওটি দেখানোর সময় শুধু নিচের বাংলা বা ইংরেজি অংশটি পড়ে শোনালেই পুরো প্রজেক্ট সুন্দরভাবে প্রেজেন্ট হয়ে যাবে।

---

## দৃশ্য ১: প্রজেক্টের পরিচিতি (`0:00 – 0:25`)
**স্ক্রিনে যা দেখাবে:** Home পেজ (`http://127.0.0.1:8000/`)

**বাংলা ভয়েসওভার:**  
> "আসসালামু আলাইকুম স্যার। আমাদের ডিজিটাল ইমেজ প্রসেসিং ল্যাব প্রজেক্টের নাম **Astrava**। এর মূল লক্ষ্য হলো চাঁদ এবং মঙ্গল গ্রহে ভবিষ্যৎ স্থায়ী বেস ও রোভার পরীক্ষার জন্য পৃথিবীর সবচেয়ে উপযুক্ত অ্যানালগ (Earth Analog) জায়গাগুলো খুঁজে বের করা। এই সিস্টেমটি সম্পূর্ণ **অফলাইন-ফার্স্ট** এবং **ডিটারমিনিস্টিক গাণিতিক অ্যালগরিদমে** তৈরি — এখানে কোনো ব্ল্যাক-বক্স AI অনুমান ব্যবহার করা হয়নি।"

**English Voiceover (Optional):**  
> "Hello Sir. Our Digital Image Processing lab project is **Astrava**, an offline-first, deterministic platform that identifies Earth analog locations for Moon and Mars base sites by combining environmental remote sensing with feature-based digital image processing."

---

## দৃশ্য ২: 3D গ্লোব, এনভায়রনমেন্টাল স্ক্রিনিং ও Explore (`0:25 – 1:05`)
**স্ক্রিনে যা দেখাবে:** Finder (`http://127.0.0.1:8000/finder.html`) → Lunar South Pole → 3D গ্লোব মার্কার → Explore ট্যাব

**বাংলা ভয়েসওভার:**  
> "এখানে আমাদের **Engine 1 — Environmental Similarity Engine ($S_e$)** পৃথিবীর মোট **৭৮,২৪৭টি** স্থলভাগ সেল (`360 × 720` গ্রিড) ৯টি NASA ও Copernicus সূচকের (বৃষ্টিপাত, MODIS NDVI, দিন-রাতের তাপমাত্রা, ঢাল, রাফনেস ইত্যাদি) ওপর **Weighted Geometric Mean** সূত্রে স্কোর করে 3D গ্লোবে র‍্যাঙ্ক করে।  
> গ্লোবে যেকোনো পয়েন্টে ক্লিক করে আমরা তার বিস্তারিত এবং **Explore** ট্যাবে গিয়ে সরাসরি সেই জায়গার **Image & Similarity Analyzer** দেখতে পারি। এছাড়া **Filters & Weights**-এ আমরা `Environmental`, `Image`, এবং `Integrated` — তিনটি স্কোরিং মোডেই গ্লোবের র‍্যাঙ্কিং বদলাতে পারি।"

---

## দৃশ্য ৩: ইন্টিগ্রেটেড প্ল্যানেটারি ইমেজ অ্যানালাইজার (`1:05 – 2:10`)
**স্ক্রিনে যা দেখাবে:** Planetary Analyzer (`http://127.0.0.1:8000/planetary-analyzer.html`) → Panel A (Moon · Lunar South Pole) vs Panel B (Kumtag Desert) → KPI Cards (`91.6%`, `82.7%`, `88.0%`) → Canny Edges → LBP Texture → 2D FFT Spectrum → Split Wipe

**বাংলা ভয়েসওভার:**  
> "এখন আমরা আসছি আমাদের মূল **Integrated Planetary Analyzer**-এ, যেখানে ৩টি ইঞ্জিন একসাথে কাজ করে:
> - **Engine 1 (Environmental $S_e$):** `91.6%`
> - **Engine 2 (Image Processing $S_i$):** `82.7%`
> - **Engine 3 (Integrated $S_c = \alpha S_e + \beta S_i$):** $\alpha = 0.60, \beta = 0.40$ ওয়েটে চূড়ান্ত স্কোর **`88.0%`**।
>
> এখানে বামদিকে **Panel A**-তে চাঁদের LRO WAC রেফারেন্স ছবি আর ডানদিকে **Panel B**-তে পৃথিবীর ক্যান্ডিডেট ছবি (**Kumtag Desert**) পাশাপাশি দেখা যাচ্ছে। আমরা ২৮টি ডিটারমিনিস্টিক DIP অপারেশনের যেকোনোটি উভয় ছবিতে একসাথে প্রয়োগ করতে পারি।  
> উপরের ট্যাব থেকে আমরা সরাসরি **Canny Edge Detection** (৫-ধাপের নিজস্ব অ্যালগরিদম), **LBP Texture Map**, **2D FFT Log Magnitude Spectrum** এবং **Split Wipe** স্লাইডার দিয়ে দুটি ছবির তুলনা করতে পারি।"

---

## দৃশ্য ৪: ৫টি ফিচার সিমিলারিটি গ্রুপ ও লাইভ গ্রাফ (`2:10 – 2:35`)
**স্ক্রিনে যা দেখাবে:** Environmental Criteria চার্ট + Image Processing Feature Similarity (5 Groups) + Intensity Histogram (32-bin) + 2D FFT Radial Frequency Profile

**বাংলা ভয়েসওভার:**  
> "নিচের ডানপাশের চার্টে আমাদের **Image Processing Similarity ($S_i$)**-এর ৫টি অর্থোগোনাল ফিচার গ্রুপ দেখানো হয়েছে — **Texture (GLCM + LBP)**, **Edge (Canny + Sobel)**, **Morphology & Roughness**, **Frequency (2D FFT)**, এবং **Histogram & Entropy**।  
> এর ঠিক নিচেই চাঁদ বনাম পৃথিবীর **৩২-বিন ইনটেনসিটি হিস্টোগ্রাম** এবং **১৬-বিন 2D FFT রেডিয়াল ফ্রিকোয়েন্সি প্রোফাইল** লাইভ গ্রাফে দেখানো হয়েছে। যেহেতু দুটি ভিন্ন গ্রহের ছবি পিক্সেল-টু-পিক্সেল অ্যালাইনড নয়, তাই `SSIM` ও `PSNR` শুধু সাপ্লিমেন্টারি মেট্রিক হিসেবে রাখা হয়েছে এবং প্রাইমারি স্কোর ফিচার-ভিত্তিকভাবে করা হয়েছে।"

---

## দৃশ্য ৫: সায়েন্টিফিক ভ্যালিডেশন ও উপসংহার (`2:35 – 3:00`)
**স্ক্রিনে যা দেখাবে:** Ranked Candidates Table + **Run Scientific Evaluation** (ROC-AUC, Precision, Recall, Weight Sensitivity Table)

**বাংলা ভয়েসওভার:**  
> "সবার নিচে রয়েছে আমাদের **Ranked Candidates টেবিল** এবং **Scientific Evaluation**। পরিচিত লুনার অ্যানালগ (`n=5`, যেমন Meteor Crater) বনাম নেগেটিভ কন্ট্রোল (`n=8`, যেমন Amazon, Dhaka)-এর ওপর আমাদের **Integrated মডেল** **`ROC-AUC = 0.95`** এবং **`Recall = 1.0`** অর্জন করেছে।  
> আর **Weight Sensitivity** টেবিল প্রমাণ করে যে শুধু ইমেজ-অনলি (`0/1`) মোডে ভুল করে Amazon শীর্ষে চলে আসে, কিন্তু **Environmental + Image Integrated (`0.6/0.4`)** মডেল অত্যন্ত স্থিতিশীলভাবে (`Spearman ρ = 0.96`) সঠিক লুনার অ্যানালগকে শীর্ষে রাখে। ধন্যবাদ স্যার!"
