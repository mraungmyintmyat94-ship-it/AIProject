ARCFACE + ACTIVE LIVENESS UPGRADE
=================================

ဤ package သည် Employee Attrition System ၏ auth.py ကို အစားထိုးရန်ဖြစ်သည်။
လက်ရှိ desktop_app.py ၏ require_login(), get_user_role(), show_admin_console() API များကို ထိန်းထားသည်။

အရေးကြီးသောအချက်
----------------
1) မူလ project folder တစ်ခုလုံးကို backup လုပ်ပါ။ အထူးသဖြင့် auth_users.db နှင့် face_data ကို မဖျက်ပါနှင့်။
2) auth.py အသစ်ကို project folder ထဲသို့ ကူးထည့်ပါ။ desktop_app.py ကို မပြောင်းရပါ။
3) Python 3.11 (64-bit) environment ကို အကြံပြုသည်။ လက်ရှိ Python 3.14 တွင် InsightFace/MediaPipe dependency wheel မရနိုင်ခြင်း ဖြစ်နိုင်သည်။
4) venv အသစ်သုံးရန် အကြံပြုသည်။ PowerShell မှ project folder ထဲတွင်:

   py -3.11 -m venv .venv_arcface
   .\.venv_arcface\Scripts\Activate.ps1
   python -m pip install --upgrade pip setuptools wheel
   pip install -r requirements_arcface.txt

5) FaceAnalysis ပထမဆုံး run သည့်အခါ InsightFace buffalo_l model ကို အလိုအလျောက် download လုပ်မည်။ Internet လိုအပ်ပြီး CPU ဖြင့် run မည်။
6) auth.py ထဲက CAMERA_INDEX = 1 ကို သင့် webcam သည် camera index 0 ဖြစ်ပါက 0 ပြောင်းပါ။
7) App ကို run ပါ။ Admin အဖြစ် Password ဖြင့် login ဝင်ပြီး Admin Console ကိုဖွင့်ပါ။ Employee တစ်ဦးချင်းစီကိုရွေးပြီး Re-register Selected Face ကိုနှိပ်ပါ။ အသစ်ဖန်တီးသော account များမှာ registration လုပ်စဉ် ArcFace template အသစ်ရရှိမည်။
8) ယခင် LBPH .yml files များကို မဖျက်ပါနှင့်။ ArcFace login အတွက် Admin က user တစ်ဦးချင်းစီကို Face ပြန် Register လုပ်ရမည်။ Password hash / user role / account records ကို မပြောင်းပါ။

CAMERA TROUBLESHOOTING
---------------------
- Webcam မပွင့်လျှင် auth.py ထဲက CAMERA_INDEX ကို 0/1 ပြောင်းစမ်းပါ။
- Windows Settings > Privacy & security > Camera မှ Desktop apps camera access ကို On လုပ်ပါ။
- Teams/Zoom/Camera app တို့က webcam ကို သုံးနေပါက ပိတ်ပါ။

SECURITY / CALIBRATION
----------------------
- FACE_SIMILARITY_THRESHOLD = 0.45 သည် starting value သာဖြစ်ပြီး အတည်ပြုထားသော universal threshold မဟုတ်ပါ။
- သင့် webcam/lighting/user population ဖြင့် genuine users နှင့် impostor users ကို စမ်းသပ်ပြီး false accept / false reject ကိုတိုင်းတာကာ threshold ကိုချိန်ညှိပါ။
- Active blink/head-turn challenge သည် အခြေခံ liveness check သာဖြစ်သည်။ Sophisticated replay, screen replay, mask, deepfake တို့ကို ကာကွယ်ကြောင်း အာမမခံပါ။ အရေးကြီးသောအချက်အလက်များအတွက် password + face, MFA နှင့် certified presentation-attack detection ကို သုံးပါ။
- Face embeddings သည် biometric data ဖြစ်သည်။ face_data folder ကို access control လုပ်ထားပြီး backup/encryption/retention policy သတ်မှတ်ပါ။
- Face login မအောင်မြင်ပါက password login ဖြင့် ဝင်နိုင်သည်။

IMPORTANT NOTE ABOUT OLD USER RECORDS
------------------------------------
လက်ရှိ auth_users.db ထဲက account များ၊ password hash များ၊ role များကို ထိန်းသိမ်းထားသည်။
LBPH .yml ကို ArcFace template အဖြစ် အလိုအလျောက် ပြောင်းလို့မရသောကြောင့် Admin Console မှ user တစ်ဦးချင်းစီကို Face ပြန် Register လုပ်ပါ။
