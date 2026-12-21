from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_support import run_cells
from IPython.display import display
run_cells(5, 110, globals())
run_cells(113, 166, globals())
run_cells(166, 193, globals())

# Import TensorFlow for the LSTM model
import tensorflow as tf

# Use six months of historical counts for each LSTM sequence.
lookback = 6

# Fit the scaler on training history only.
scaler = StandardScaler().fit(panel.loc[panel.Month_Year < cutoff, ['Count']])

# Create sequences separately for each borough.
def sequences(data):
    rows = []
    for borough, group in data.groupby('Borough_SNT'):
        group = group.sort_values('Month_Year')
        values = scaler.transform(group[['Count']]).ravel()
        for i in range(lookback,len(group)):
            rows.append((borough,group.Month_Year.iloc[i],values[i-lookback:i],values[i]))
    return pd.DataFrame(rows,columns=['Borough_SNT','Month_Year','sequence','target'])

seq = sequences(panel)

seq_train = seq[seq.Month_Year < cutoff]

seq_test = test[['Borough_SNT','Month_Year']].merge(seq,on=['Borough_SNT','Month_Year'],validate='one_to_one')

def seq_x(frame):
    return np.stack(frame.sequence).astype('float32')[...,None]

tf.keras.utils.set_random_seed(SEED)

lstm = tf.keras.Sequential([tf.keras.layers.Input((lookback,1)),tf.keras.layers.LSTM(16),tf.keras.layers.Dense(1)])

lstm.compile(optimizer='adam',loss='mse')

# Train the model using the prepared training data.
history = lstm.fit(seq_x(seq_train),seq_train.target.to_numpy(),epochs=30,batch_size=32,verbose=0,shuffle=False)

# Generate predictions using the trained model.
predictions['LSTM'] = np.maximum(0,scaler.inverse_transform(lstm.predict(seq_x(seq_test),verbose=0)).ravel())

plt.plot(history.history['loss'])
plt.title('LSTM training loss')
plt.xlabel('Epoch')
plt.show()