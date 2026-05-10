import numpy as np
import matplotlib.pyplot as plt
import scipy.io as spio
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import tensorflow as tf
import random
import time
import os
from datetime import datetime
import argparse

random.seed(654)
tf.random.set_seed(654)

def read_mitbih(filename, max_time=100, classes=['F', 'N', 'S', 'V', 'Q'], max_nlabel=100, trainset=1):
    def normalize(data):
        data = np.nan_to_num(data)  # removing NaNs and Infs
        data = data - np.mean(data)
        data = data / np.std(data)
        return data

    # read data
    data = []
    samples = spio.loadmat(filename + ".mat")
    if trainset == 1: # DS1
        samples = samples['s2s_mitbih_DS1']
    else: # DS2
        samples = samples['s2s_mitbih_DS2']

    values = samples[0]['seg_values']
    labels = samples[0]['seg_labels']
    num_annots = sum([item.shape[0] for item in values])

    n_seqs = num_annots // max_time
    
    # add all segments(beats) together
    l_data = 0
    for i, item in enumerate(values):
        l = item.shape[0]
        for itm in item:
            if l_data == n_seqs * max_time:
                break
            data.append(itm[0])
            l_data += 1

    # add all labels together
    l_lables = 0
    t_lables = []
    for i, item in enumerate(labels):
        if len(t_lables) == n_seqs * max_time:
            break
        item = item[0]
        for lebel in item:
            if l_lables == n_seqs * max_time:
                break
            t_lables.append(str(lebel))
            l_lables += 1

    del values
    data = np.asarray(data)
    shape_v = data.shape
    data = np.reshape(data, [shape_v[0], -1])
    t_lables = np.array(t_lables)
    _data = np.asarray([], dtype=np.float64).reshape(0, shape_v[1])
    _labels = np.asarray([], dtype='<U1').reshape(0,)
    
    for cl in classes:
        _label = np.where(t_lables == cl)[0]
        permute = np.random.permutation(len(_label))
        _label = _label[permute[:max_nlabel]]
        _data = np.concatenate((_data, data[_label]))
        _labels = np.concatenate((_labels, t_lables[_label]))

    data = _data[:(len(_data) // max_time) * max_time, :]
    _labels = _labels[:(len(_data) // max_time) * max_time]

    # split data into sublist of 100=se_len values
    data = [data[i:i + max_time] for i in range(0, len(data), max_time)]
    labels = [_labels[i:i + max_time] for i in range(0, len(_labels), max_time)]
    
    # shuffle
    permute = np.random.permutation(len(labels))
    data = np.asarray(data)[permute]
    labels = np.asarray(labels)[permute]

    print('Records processed!')
    return data, labels

def evaluate_metrics(confusion_matrix):
    FP = confusion_matrix.sum(axis=0) - np.diag(confusion_matrix)
    FN = confusion_matrix.sum(axis=1) - np.diag(confusion_matrix)
    TP = np.diag(confusion_matrix)
    TN = confusion_matrix.sum() - (FP + FN + TP)
    
    # Sıfıra bölme hatasını önlemek için epsilon
    epsilon = 1e-7
    TPR = TP / (TP + FN + epsilon)
    TNR = TN / (TN + FP + epsilon)
    PPV = TP / (TP + FP + epsilon)
    NPV = TN / (TN + FN + epsilon)
    
    ACC = (TP + TN) / (TP + FP + FN + TN + epsilon)
    ACC_macro = np.mean(ACC) 

    return ACC_macro, ACC, TPR, TNR, PPV

def batch_data(x, y, batch_size):
    shuffle = np.random.permutation(len(x))
    start = 0
    x = x[shuffle]
    y = y[shuffle]
    while start + batch_size <= len(x):
        yield x[start:start+batch_size], y[start:start+batch_size]
        start += batch_size

def build_seq2seq_model(input_depth, max_time, n_channels, num_units, bidirectional, char2numY):
    # Encoder Inputs
    encoder_inputs = tf.keras.Input(shape=(max_time, input_depth), name='encoder_inputs')
    
    # (batch, max_time, input_depth) -> (batch, max_time, n_channels, features)
    _inputs = tf.keras.layers.Reshape((max_time, n_channels, input_depth // n_channels))(encoder_inputs)

    # TimeDistributed CNN Feature Extractor
    conv1 = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Conv1D(filters=32, kernel_size=2, strides=1, padding='same', activation='relu')
    )(_inputs)
    max_pool_1 = tf.keras.layers.TimeDistributed(
        tf.keras.layers.MaxPooling1D(pool_size=2, strides=2, padding='same')
    )(conv1)

    conv2 = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Conv1D(filters=64, kernel_size=2, strides=1, padding='same', activation='relu')
    )(max_pool_1)
    max_pool_2 = tf.keras.layers.TimeDistributed(
        tf.keras.layers.MaxPooling1D(pool_size=2, strides=2, padding='same')
    )(conv2)

    conv3 = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Conv1D(filters=128, kernel_size=2, strides=1, padding='same', activation='relu')
    )(max_pool_2)

    # Flatten CNN output for RNN
    data_input_embed = tf.keras.layers.TimeDistributed(tf.keras.layers.Flatten())(conv3)
    
    # DEĞİŞİKLİK 2a: CNN'in ezberini kırmak için Dropout eklendi (%30)
    data_input_embed = tf.keras.layers.Dropout(0.3)(data_input_embed)

    # Encoder RNN
    if bidirectional:
        encoder_lstm = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(num_units, return_state=True))
        enc_out, forward_h, forward_c, backward_h, backward_c = encoder_lstm(data_input_embed)
        state_h = tf.keras.layers.Concatenate()([forward_h, backward_h])
        state_c = tf.keras.layers.Concatenate()([forward_c, backward_c])
        encoder_states = [state_h, state_c]
        dec_units = num_units * 2
    else:
        encoder_lstm = tf.keras.layers.LSTM(num_units, return_state=True)
        enc_out, state_h, state_c = encoder_lstm(data_input_embed)
        encoder_states = [state_h, state_c]
        dec_units = num_units

    # Decoder Inputs
    decoder_inputs = tf.keras.Input(shape=(None,), name='decoder_inputs')
    embed_size = 10
    
    decoder_embedding = tf.keras.layers.Embedding(len(char2numY), embed_size, name='dec_embedding')(decoder_inputs)
    
    # DEĞİŞİKLİK 2b: LSTM içine Dropout eklendi (%20)
    decoder_lstm = tf.keras.layers.LSTM(dec_units, return_sequences=True, return_state=True, dropout=0.2)
    
    decoder_outputs, _, _ = decoder_lstm(decoder_embedding, initial_state=encoder_states)

    decoder_dense = tf.keras.layers.Dense(len(char2numY))
    logits = decoder_dense(decoder_outputs)

    model = tf.keras.Model(inputs=[encoder_inputs, decoder_inputs], outputs=logits)
    return model

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def main():
    parser = argparse.ArgumentParser()
    # DEĞİŞİKLİK: Default epoch sayısı 500'den 50'ye düşürüldü
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--max_time', type=int, default=10)
    parser.add_argument('--test_steps', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=20)
    parser.add_argument('--data_dir', type=str, default='data/s2s_mitbih_aami_DS1DS2')
    parser.add_argument('--bidirectional', type=str2bool, default=False)
    parser.add_argument('--num_units', type=int, default=128)
    parser.add_argument('--n_oversampling', type=int, default=6000)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints-seq2seq_DS1DS2')
    parser.add_argument('--ckpt_name', type=str, default='seq2seq_mitbih_DS1DS2.ckpt')
    parser.add_argument('--classes', nargs='+', type=str, default=['N', 'S','V'])
    args = parser.parse_args()
    run_program(args)

def run_program(args):
    print(args)
    max_time = args.max_time
    epochs = args.epochs
    batch_size = args.batch_size
    num_units = args.num_units
    bidirectional = args.bidirectional
    n_oversampling = args.n_oversampling
    checkpoint_dir = args.checkpoint_dir
    ckpt_name = args.ckpt_name
    test_steps = args.test_steps
    classes = args.classes
    filename = args.data_dir

    X_train, y_train = read_mitbih(filename, max_time, classes=classes, max_nlabel=50000, trainset=1)
    X_test, y_test = read_mitbih(filename, max_time, classes=classes, max_nlabel=50000, trainset=0)
    input_depth = X_train.shape[2]
    n_channels = 10
    print("# of sequences: ", len(X_train))

    classes_unique = np.unique(y_train)
    char2numY = dict(zip(classes_unique, range(len(classes_unique))))
    n_classes = len(classes_unique)
    
    print('Classes (training): ', classes_unique)
    for cl in classes_unique:
        print(cl, len(np.where(y_train.flatten() == cl)[0]))

    print('Classes (test): ', classes_unique)
    for cl in classes_unique:
        print(cl, len(np.where(y_test.flatten() == cl)[0]))

    char2numY['<GO>'] = len(char2numY)
    num2charY = dict(zip(char2numY.values(), char2numY.keys()))

    y_train = [[char2numY['<GO>']] + [char2numY[y_] for y_ in date] for date in y_train]
    y_test = [[char2numY['<GO>']] + [char2numY[y_] for y_ in date] for date in y_test]
    y_test = np.asarray(y_test)
    y_train = np.array(y_train)

    y_seq_length = len(y_train[0]) - 1

    # Model inisiyalizasyonu
    model = build_seq2seq_model(input_depth, max_time, n_channels, num_units, bidirectional, char2numY)
    
    # DEĞİŞİKLİK 3: Öğrenme oranı (learning rate) yarı yarıya düşürüldü (1e-3 -> 5e-4)
    optimizer = tf.keras.optimizers.RMSprop(learning_rate=5e-4)
    loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction='none')

    def loss_function(real, pred):
        loss_ = loss_object(real, pred)
        return tf.reduce_mean(loss_)

    # over-sampling: SMOTE
    X_train = np.reshape(X_train, [X_train.shape[0] * X_train.shape[1], -1])
    y_train_flat = y_train[:, 1:].flatten()

    nums = []
    for cl in classes_unique:
        ind = char2numY[cl]
        nums.append(len(np.where(y_train_flat == ind)[0]))

    # DEĞİŞİKLİK 1: Azınlık sınıflarının sayısı (S ve V), çoğunluk olan N sınıfının sayısına (nums[0]) eşitlendi
    ratio = {0: nums[0], 1: nums[0], 2: nums[0]}
    
    print(f"SMOTE Ratio applied: {ratio}")
    sm = SMOTE(random_state=12, sampling_strategy=ratio)
    X_train, y_train_flat = sm.fit_resample(X_train, y_train_flat)

    X_train = X_train[:(X_train.shape[0] // max_time) * max_time, :]
    y_train_flat = y_train_flat[:(X_train.shape[0] // max_time) * max_time]

    X_train = np.reshape(X_train, [-1, X_test.shape[1], X_test.shape[2]])
    y_train_flat = np.reshape(y_train_flat, [-1, y_test.shape[1] - 1])
    
    y_train = [[char2numY['<GO>']] + [y_ for y_ in date] for date in y_train_flat]
    y_train = np.array(y_train)

    print("------------------y_train samples--------------------")
    for ii in range(2):
        print(''.join([num2charY[y_] for y_ in list(y_train[ii+5])]))

    @tf.function
    def train_step(source_batch, target_batch):
        dec_input = target_batch[:, :-1]
        real = target_batch[:, 1:]
        
        with tf.GradientTape() as tape:
            # Dropout katmanlarının çalışması için training=True olmalı
            predictions = model([source_batch, dec_input], training=True)
            loss = loss_function(real, predictions)
            
            # L2 Loss
            l2_loss = tf.add_n([tf.nn.l2_loss(v) for v in model.trainable_variables if 'bias' not in v.name]) * 0.001
            total_loss = loss + l2_loss

        gradients = tape.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return total_loss, predictions

    def test_model():
        acc_track = []
        sum_test_conf = []
        for batch_i, (source_batch, target_batch) in enumerate(batch_data(X_test, y_test, batch_size)):
            dec_input = np.zeros((len(source_batch), 1), dtype=np.int32) + char2numY['<GO>']
            
            for i in range(y_seq_length):
                # Test aşamasında ezber kırma mekanizmaları kapatılır (training=False)
                predictions = model([source_batch, dec_input], training=False)
                # Sadece son zaman adımının tahmini alıyoruz
                prediction_id = tf.argmax(predictions[:, -1, :], axis=-1, output_type=tf.int32)
                dec_input = np.hstack([dec_input, np.expand_dims(prediction_id, 1)])

            acc_track.append(dec_input[:, 1:] == target_batch[:, 1:])
            y_true = target_batch[:, 1:].flatten()
            y_pred = dec_input[:, 1:].flatten()
            sum_test_conf.append(confusion_matrix(y_true, y_pred, labels=list(range(len(char2numY)-1))))

        sum_test_conf = np.mean(np.array(sum_test_conf, dtype=np.float32), axis=0)

        acc_avg, acc, sensitivity, specificity, PPV = evaluate_metrics(sum_test_conf)
        print('Average Accuracy is: {:>6.4f} on test set'.format(acc_avg))
        for index_ in range(n_classes):
            print("\t{} rhythm -> Sensitivity: {:1.4f}, Specificity: {:1.4f}, Precision (PPV): {:1.4f}, Accuracy: {:1.4f}".format(
                classes_unique[index_], sensitivity[index_], specificity[index_], PPV[index_], acc[index_]))
        return acc_avg, acc, sensitivity, specificity, PPV

    # Checkpoint mekanizması
    if not os.path.exists(checkpoint_dir):
        os.mkdir(checkpoint_dir)
        
    checkpoint = tf.train.Checkpoint(optimizer=optimizer, model=model)
    manager = tf.train.CheckpointManager(checkpoint, directory=checkpoint_dir, max_to_keep=3)

    # ÖNCEKİ HATANIN DÜZELTİLDİĞİ YER (Modern Keras count_params kullanımı)
    print('# of Params: ', model.count_params())
    print(str(datetime.now()))

    if manager.latest_checkpoint:
        checkpoint.restore(manager.latest_checkpoint)
        print("Restored from {}".format(manager.latest_checkpoint))
        test_model()
    else:
        loss_track = []
        for epoch_i in range(epochs):
            start_time = time.time()
            train_acc = []
            
            for batch_i, (source_batch, target_batch) in enumerate(batch_data(X_train, y_train, batch_size)):
                batch_loss, batch_logits = train_step(source_batch, target_batch)
                loss_track.append(batch_loss.numpy())
                
                predictions_argmax = tf.argmax(batch_logits, axis=-1).numpy()
                train_acc.append(predictions_argmax == target_batch[:, 1:])

            accuracy = np.mean(train_acc)
            print('Epoch {:3} Loss: {:>6.3f} Accuracy: {:>6.4f} Epoch duration: {:>6.3f}s'.format(
                  epoch_i, batch_loss.numpy(), accuracy, time.time() - start_time))

            if epoch_i % test_steps == 0:
                acc_avg, acc, sensitivity, specificity, PPV = test_model()
                print('loss {:.4f} after {} epochs (batch_size={})'.format(loss_track[-1], epoch_i + 1, batch_size))
                save_path = manager.save()
                print("Model saved in path: %s" % save_path)

        plt.plot(loss_track)
        plt.show()

    print(str(datetime.now()))

if __name__ == '__main__':
    main()


