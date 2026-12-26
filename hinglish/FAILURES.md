# Failure analysis — strong evaluation

Lattice B4 misses where fuzzy hits (from results_strong.json):

- query `jaagruk eski maang`
  gold: Sab samvab hai janta jagkruk ho aoor neta sarkar sai easki mang kerea julus niklea sava ho etc
- query `yoga rukna isha`
  gold: esha yog kandra m kaise aa sakte h or esha m kitne din rukhna padega... or kya vaha rhne ka aayojan hoga kya plzzz tell me
- query `kheenchna todna rajneeti`
  gold: Ek ke Dil ko Kodna ,Ek Sikh Bhai ke Dil ko Bhashan De Kar Khichna Kya Dirty Rajneti h Sir ji... Equal Kab honge Really or Bhashan
- query `dein broker transfer`
  gold: trading accounts se brocker kisi aur bank me pesa tranfer kar de to kya hame karna chahiye
- query `satyanaash piyunga daaru`
  gold: Mai daru nahi peeta....leking jo din jio ka satyanas hoga ees din daru piyuga...mask bhai bhej do
- query `kaamyabi khushiyan dein`
  gold: Jo knowledge aap free me dete Ho WO knowledge koi paise dekar bhi nahi de sakta...Allah Aapko Aur Khushiya De ..Aur Badi kaamyaabi se Nawaze
- query `bhagwa lehraya chahta`
  gold: Sabse bada gunda vah hai Jo chaha tha Hara jhanda nikaalne ke liye aur bhagava jhanda lahraya tha uske liye ISI vajah se danga bhadka hua hai
- query `humko chahiye`
  gold: Theek hai, aarakshan nahi chahiye humko, lekin samaj mein saman adhikar hona chahiye. Aapke ghar mein hamara shaadi‑vivah hona chahiye, humein koi chhoti jaati 

Patterns: rare/merged tokens (e.g. joined words), variants absent
from train dictionary, and short-token collisions. Aksharantar-only
ablation (0.037) shows transliteration lexicon alone does not cover
chat spelling; COMI chat normalization is the main signal.

Update 2026-12-26: joined tokens now have a help layer.
`segment_token` splits a joined query term into document words and
`suggest_query` offers the split as the corrected query. This does
not change the evaluation numbers above; it only rescues the query
at search time when the parts exist in the documents.
