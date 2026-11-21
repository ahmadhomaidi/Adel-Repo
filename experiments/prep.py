import re, pandas as pd, emoji
SLANG={'gk':'tidak','gak':'tidak','ga':'tidak','nggak':'tidak','ngga':'tidak','enggak':'tidak','tdk':'tidak','g':'tidak','tak':'tidak',
'yg':'yang','dg':'dengan','dgn':'dengan','utk':'untuk','untk':'untuk','dlm':'dalam','sdh':'sudah','udh':'sudah','udah':'sudah','dah':'sudah',
'blm':'belum','blom':'belum','bgt':'banget','bngt':'banget','sy':'saya','aq':'aku','klo':'kalau','kalo':'kalau','krn':'karena','karna':'karena',
'knp':'kenapa','knapa':'kenapa','gmn':'bagaimana','gmna':'bagaimana','gimana':'bagaimana','gimna':'bagaimana','dmn':'dimana','tp':'tapi',
'jg':'juga','aja':'saja','aj':'saja','sj':'saja','bs':'bisa','bsa':'bisa','lg':'lagi','sm':'sama','hrs':'harus','trs':'terus','trus':'terus',
'mksh':'terima kasih','makasih':'terima kasih','trims':'terima kasih','thx':'terima kasih','tks':'terima kasih','apk':'aplikasi','app':'aplikasi',
'apdate':'update','apdet':'update','updet':'update','eror':'error','erorr':'error','muhon':'mohon','moho':'mohon','mhn':'mohon','min':'admin',
'mantul':'mantap','mantab':'mantap','muantap':'mantap','mantappp':'mantap','mantapp':'mantap','pakek':'pakai','pake':'pakai','d':'di','dr':'dari',
'sdg':'sedang','skrg':'sekarang','skrng':'sekarang','bnyk':'banyak','byk':'banyak','org':'orang','ortu':'orang tua','hp':'handphone','ok':'oke','oke':'oke',
'bener':'benar','bnr':'benar','emg':'memang','emang':'memang','gitu':'begitu','gini':'begini','ginian':'begini','kyk':'seperti','kayak':'seperti','kaya':'seperti',
'nyobak':'mencoba','nyoba':'mencoba','ngasih':'memberi','kasih':'beri','lemot':'lambat','lemut':'lambat','dolowd':'download','donlod':'download','bayarnya':'bayar'}
def normalize(t):
    t=emoji.demojize(t, delimiters=(' :',': '), language='alias')
    t=t.lower()
    t=re.sub(r'http\S+|www\.\S+',' ',t)
    t=re.sub(r'(\w)\1{2,}',r'\1',t)          # muantappp -> mantap-ish
    t=re.sub(r'(\w+)2\b',r'\1 \1',t)          # anak2 -> anak anak
    t=re.sub(r"[^a-z0-9:_'\s]",' ',t)
    toks=[SLANG.get(w,w) for w in t.split()]
    return re.sub(r'\s+',' ',' '.join(toks)).strip()
def light(t):  # for BERT: keep punctuation, only whitespace/urls cleaned
    t=re.sub(r'http\S+',' ',t); return re.sub(r'\s+',' ',t).strip()
if __name__=='__main__':
    df=pd.read_pickle('parsed.pkl')
    d=df[df.text!=''].copy()
    d=d.rename(columns={'Star Rating':'star','Review Submit Date and Time':'date','App Version Name':'app_version'})
    d['star']=d.star.astype(int)
    d=d[['date','app_version','star','text']].reset_index(drop=True)
    d['text_bert']=d.text.map(light)
    d['text_norm']=d.text.map(normalize)
    d=d[d.text_norm.str.len()>0].reset_index(drop=True)
    d.to_pickle('clean.pkl'); print(d.shape); print(d.sample(8,random_state=3)[['text','text_norm']].to_string())
