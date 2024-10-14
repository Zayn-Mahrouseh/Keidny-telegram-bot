import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1' 
from io import BytesIO
import logging
import cv2
from telegram import Update
from telegram.ext import ApplicationBuilder, ContextTypes, CommandHandler, filters, MessageHandler, CallbackContext
import numpy as np
import keras

Token = '7998093323:AAE_Um6DFzQIvpdyNo0wosXSeCHCOePIANI'
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

model = keras.models.load_model("/mnt/c/Users/zienm/Downloads/kidney.h5")
model.compile(optimizer = keras.optimizers.Adam(),
              loss = keras.losses.SparseCategoricalCrossentropy(),
              metrics=['accuracy']
              )

classes_names = ['Cyst','Normal','Stone','Tumor']

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await context.bot.send_message(chat_id=update.effective_chat.id, text="""WellCome To Kidney Diagnosis Bot!
Please upload a photo to diagnois it""")

async def help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await context.bot.send_message(chat_id=update.effective_chat.id, text="""
This Bot aiming to diagnois ct kidney images to one of this four classes :
1- normal
2- stone 
3- cyst
4- tumor
please upload photo to diagnois it! 
/start -> start this Bot
/help -> give you information about the Bot
""")
    
async def handel_message(update: Update, context: CallbackContext):
    await update.message.reply_text("Please send a CT KIDNEY IMAGE !")

async def handel_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    new_file = await update.message.effective_attachment[-1].get_file()
    file = BytesIO(await new_file.download_as_bytearray())
    f = np.asarray(bytearray(file.read()),dtype=np.uint8)

    img = cv2.imdecode(f ,cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img,cv2.COLOR_RGB2BGR)
    img = np.array([cv2.resize(img,(224,224))])
    
    pr = model.predict(img)
    print(classes_names[np.argmax(pr)])

    await context.bot.send_message(chat_id=update.effective_chat.id, text=f"The classification of this image is : {classes_names[np.argmax(pr)]}")
    

if __name__ == '__main__':
    application = ApplicationBuilder().token(Token).build()
    start_handler = CommandHandler('start', start)
    help_handler = CommandHandler('help', help)
    message_handler = MessageHandler(filters.TEXT,handel_message )
    photo_handler = MessageHandler(filters.PHOTO,handel_photo )
    application.add_handler(start_handler)
    application.add_handler(help_handler)
    application.add_handler(message_handler)
    application.add_handler(photo_handler)

    application.run_polling()