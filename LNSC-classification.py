import os
import cv2
import numpy as np
import glob
import pandas as pd
import tensorflow.compat.v1 as tf
from matplotlib import pyplot as plt
from PIL import Image
from checkmate import checkmate
from sklearn.metrics import  auc ,precision_recall_curve, roc_auc_score
from time import sleep
from tqdm import tqdm
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import f1_score
tf.disable_eager_execution()###############################


os.environ["CUDA_VISIBLE_DEVICES"] = "0"

all_loss = []
all_auc = []
mi = []

batch_size = 4
#判别器学习率大于生成器
G_learning_rate = 0.0001#0.0001
D_learning_rate = 0.0001#0.0001
C_learning_rate = 0.00001
#MSE_learning_rate = 0.0001
sca = 5e-4 #5e-4
gca = 5e-4 #5e-4
dca = 5e-4 #5e-4
smooth = 0.1
train_dir = 'D:/Researches/LCID/GAN_log/'
train_result = 'D:/Researches/LCID/GAN_log/'
theta = 0.01  
#drop_conv = 0.2
train_filenames = glob.glob("D:/Researches/LCID/data/tfrecord/train_45/*.tfrecords")

test_filenames = glob.glob("D:/Researches/LCID/data/tfrecord/test_45/*.tfrecords")

train_num = len(train_filenames)

def switch_norm_yuanshi(x, scope='switch_norm') :
	with tf.variable_scope(scope) :
		ch = x.shape[-1]
		eps = 1e-5

		batch_mean, batch_var = tf.nn.moments(x, [0, 1, 2], keep_dims=True)
		ins_mean, ins_var = tf.nn.moments(x, [1, 2], keep_dims=True)
		layer_mean, layer_var = tf.nn.moments(x, [1, 2, 3], keep_dims=True)

		gamma = tf.get_variable("gamma", [ch], initializer=tf.constant_initializer(1.0))
		beta = tf.get_variable("beta", [ch], initializer=tf.constant_initializer(0.0))

		mean_weight = tf.nn.softmax(tf.get_variable("mean_weight", [3], initializer=tf.constant_initializer(1.0)))
		var_wegiht = tf.nn.softmax(tf.get_variable("var_weight", [3], initializer=tf.constant_initializer(1.0)))

		mean = mean_weight[0] * batch_mean + mean_weight[1] * ins_mean + mean_weight[2] * layer_mean
		var = var_wegiht[0] * batch_var + var_wegiht[1] * ins_var + var_wegiht[2] * layer_var

		x = (x - mean) / (tf.sqrt(var + eps))
		x = x * gamma + beta

		return x 

def switch_norm(x, scope='switch_norm') :
	with tf.variable_scope(scope) :
		ch = x.shape[-1]
		eps = 1e-5
		ins_mean, ins_var = tf.nn.moments(x, axes=1, keep_dims=True)

		gamma = tf.get_variable("gamma", [ch], initializer=tf.constant_initializer(1.0))
		beta = tf.get_variable("beta", [ch], initializer=tf.constant_initializer(0.0))

		mean = ins_mean
		var = ins_var 

		x = (x - mean) / (tf.sqrt(var + eps))
		x = x * gamma + beta
		return x

def convlayer(inputx,kernel_sum,kernel_size,stride,phase):
	inputx_1 = tf.layers.conv3d(inputx, 2*kernel_sum,kernel_size,strides=stride,kernel_regularizer= tf.keras.regularizers.l2(sca),padding='same')
	inputx_1 = tf.nn.relu(tf.layers.batch_normalization(inputx_1, training=phase))
	inputx_2 = tf.layers.conv3d(inputx, 2*kernel_sum,kernel_size,strides=stride,dilation_rate = 2,kernel_regularizer= tf.keras.regularizers.l2(sca),padding='same')
	inputx_2 = tf.nn.relu(tf.layers.batch_normalization(inputx_2, training=phase))
	conv1_1 = tf.concat([inputx_1,inputx_2],axis = 4)

	conv1_2 = tf.layers.conv3d(conv1_1,kernel_sum,kernel_size,strides=stride, kernel_regularizer= tf.keras.regularizers.l2(sca),padding='same')
	conv1_2 = tf.nn.relu(tf.layers.batch_normalization(conv1_2, training=phase))

	return conv1_2


def test_tfrecord(name,batchsize):

	fileNameQue = tf.train.string_input_producer(name, shuffle=False)
	reader = tf.TFRecordReader()
	key,value = reader.read(fileNameQue)
	features = tf.parse_single_example(value,features={ 'img_raw45': tf.FixedLenFeature([], tf.string),
											'img_raw45_MPN': tf.FixedLenFeature([], tf.string),
											'img_raw45_BPN': tf.FixedLenFeature([], tf.string),
											'img_lab' : tf.FixedLenFeature([], tf.int64),
											'img_diameter' : tf.FixedLenFeature([], tf.int64)})

	img45 = tf.decode_raw(features["img_raw45"], tf.float32)
	img30 = tf.decode_raw(features["img_raw45_MPN"], tf.float32)
	img20 = tf.decode_raw(features["img_raw45_BPN"], tf.float32)
	#label = tf.decode_raw(features["img_lab"], tf.int64)
	img45 = tf.reshape(img45,[45,45,45,1])
	img30 = tf.reshape(img30,[45,45,45,1])
	img20 = tf.reshape(img20,[45,45,45,1])

	label = tf.cast(features["img_lab"],tf.int64)
	SI = tf.cast(features["img_diameter"],tf.int64)
	img_batch45,img_batch30,img_batch20, label_batch, super_infor = tf.train.batch([img45,img30,img20,label,SI],batch_size=batchsize,capacity=256)
	return img_batch45,img_batch30,img_batch20,label_batch,super_infor

def read_tfrecord(name,batchsize):
	fileNameQue = tf.train.string_input_producer(name, shuffle=False)
	reader = tf.TFRecordReader()
	key,value = reader.read(fileNameQue)
	features = tf.parse_single_example(value,features={ 'img_raw45': tf.FixedLenFeature([], tf.string),
											'img_raw45_MPN': tf.FixedLenFeature([], tf.string),
											'img_raw45_BPN': tf.FixedLenFeature([], tf.string),
											'img_lab' : tf.FixedLenFeature([], tf.int64),
											'img_diameter' : tf.FixedLenFeature([], tf.int64)})

	img45 = tf.decode_raw(features["img_raw45"], tf.float32)
	img30 = tf.decode_raw(features["img_raw45_MPN"], tf.float32)
	img20 = tf.decode_raw(features["img_raw45_BPN"], tf.float32)
	#label = tf.decode_raw(features["img_lab"], tf.int64)
	img45 = tf.reshape(img45,[45,45,45,1])
	img30 = tf.reshape(img30,[45,45,45,1])
	img20 = tf.reshape(img20,[45,45,45,1])

	label = tf.cast(features["img_lab"],tf.int64)
	SI = tf.cast(features["img_diameter"],tf.int64)
	img_batch45,img_batch30,img_batch20, label_batch,super_infor = tf.train.batch([img45,img30,img20,label,SI],batch_size=batchsize,capacity=256)

	return img_batch45,img_batch30,img_batch20,label_batch,super_infor

def text_save(filename, data):#filename为写入CSV文件的路径，data为要写入数据列表.
	file = open(filename,'w')
	for i in range(len(data)):
		s = str(data[i]).replace('[','').replace(']','')#去除[],这两行按数据不同，可以选择
		s = s.replace("'",'').replace(',','') +'\n'   #去除单引号，逗号，每行末尾追加换行符
		#s = s.replace("'",'') +'\n'
		file.write(s)
	file.close()
	print(filename,':保存成功')

def max_pool_2x2(x):
	pool2d = tf.nn.max_pool3d(x, ksize=[1, 2, 2, 2, 1], strides=[1, 2, 2, 2, 1], padding='SAME')
	return pool2d

def crop_and_concat22(x1, x2):
	x1_shape = tf.shape(x1)
	x2_shape = tf.shape(x2)
	# offsets for the top left corner of the crop
	offsets = [0, (x1_shape[1] - x2_shape[1]) // 2, (x1_shape[2] - x2_shape[2]) // 2,(x1_shape[3] - x2_shape[3]) // 2, 0]
	size = [-1, x2_shape[1], x2_shape[2],x2_shape[3], -1]
	x1_crop = tf.slice(x1, offsets, size)
	return tf.concat([x1_crop, x2], 4)

def crop_and_concat(x1, x2):
	return tf.concat([x1, x2], 4)

def concat3D(x1, x2):
	x1_shape = tf.shape(x1)
	x2_shape = tf.shape(x2)
	# offsets for the top left corner of the crop
	offsets = [0, (x1_shape[1] - x2_shape[1]) // 2, (x1_shape[2] - x2_shape[2]) // 2,(x1_shape[3] - x2_shape[3]) // 2, 0]
	size = [-1, x2_shape[1], x2_shape[2],x2_shape[3], -1]
	x1_crop = tf.slice(x1, offsets, size)
	return tf.concat([x1_crop, x2], 4)


def SSB(I_BPN,I_MPN,I_OPN,num_channel,phase):
	fusion_data = tf.concat([I_BPN,I_MPN,I_OPN],axis=-1)
	f_BPN = tf.layers.conv3d(fusion_data,num_channel,1,strides=1,padding='valid')
	f_BPN = tf.nn.relu(tf.layers.batch_normalization(f_BPN, training=phase))
	f_MPN = tf.layers.conv3d(fusion_data,num_channel,1,strides=1,padding='valid')
	f_MPN = tf.nn.relu(tf.layers.batch_normalization(f_MPN, training=phase))
	f_OPN = tf.layers.conv3d(fusion_data,num_channel,1,strides=1,padding='valid')
	f_OPN = tf.nn.relu(tf.layers.batch_normalization(f_OPN, training=phase))
	O_BPN = f_BPN + I_BPN
	O_MPN = f_MPN + I_MPN
	O_OPN = f_OPN + I_OPN
	return O_BPN,O_MPN,O_OPN

def UCB(inputx,kernel_sum,kernel_size,stride,phase):
	
	inputx_1 = tf.layers.conv3d_transpose(inputx, kernel_sum,kernel_size,strides=2,kernel_regularizer= tf.keras.regularizers.l2(sca),padding='same')
	inputx_1 = tf.nn.relu(tf.layers.batch_normalization(inputx_1, training=phase))
	inputx_2 = tf.layers.conv3d(inputx_1, kernel_sum,kernel_size,strides=stride,kernel_regularizer= tf.keras.regularizers.l2(sca),padding='same')
	inputx_2 = tf.nn.relu(tf.layers.batch_normalization(inputx_2, training=phase))
	return inputx_2



CW = [16,32,64,128,256]

def softmax(a,b,c,d):
	sum_ab = np.exp(a)+np.exp(b)+np.exp(c)+np.exp(d)
	sa = np.exp(a)/sum_ab
	sb = np.exp(b)/sum_ab
	sc = np.exp(c)/sum_ab
	sd = np.exp(d)/sum_ab
	return [sa,sb,sc,sd]

#
def generator(input_data20,input_data30,input_data45,n_class,phase=True,reuse=False):
	with tf.variable_scope("generator", reuse=reuse):

		with tf.name_scope('net45_BPN_conv1'):
			input_data20_conv0 = tf.layers.conv3d(input_data20,CW[0],7,strides=2,padding='same',kernel_regularizer = tf.keras.regularizers.l2(3*gca))
			input_data20_conv0 = tf.nn.relu(tf.layers.batch_normalization(input_data20_conv0, training=phase))
			input_data20_conv0 = tf.layers.conv3d(input_data20_conv0,CW[0],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data20_conv1 = tf.nn.relu(tf.layers.batch_normalization(input_data20_conv0, training=phase))
			print('#'*20)
			print(input_data20_conv1)
		with tf.name_scope('net45_MPN_conv1'):
			input_data30_conv0 = tf.layers.conv3d(input_data30,CW[0],7,strides=2,padding='same',kernel_regularizer = tf.keras.regularizers.l2(3*gca))
			input_data30_conv0 = tf.nn.relu(tf.layers.batch_normalization(input_data30_conv0, training=phase))
			input_data30_conv0 = tf.layers.conv3d(input_data30_conv0,CW[0],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data30_conv1 = tf.nn.relu(tf.layers.batch_normalization(input_data30_conv0, training=phase))		
	
		with tf.name_scope('net45_OPN_conv1'):
			input_data45_conv0 = tf.layers.conv3d(input_data45,CW[0],7,strides=2,padding='same',kernel_regularizer = tf.keras.regularizers.l2(3*gca))
			input_data45_conv0 = tf.nn.relu(tf.layers.batch_normalization(input_data45_conv0, training=phase))
			input_data45_conv0 = tf.layers.conv3d(input_data45_conv0,CW[0],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data45_conv1 = tf.nn.relu(tf.layers.batch_normalization(input_data45_conv0, training=phase))
		
		with tf.name_scope('net20_conv2'):
			input_data20_conv2 = tf.layers.conv3d(input_data20_conv1,CW[1],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data20_conv2 = tf.nn.relu(tf.layers.batch_normalization(input_data20_conv2, training=phase))			
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv2_20 = input_data20_conv2
			for i in range(1):
				input_data20_conv2 = convlayer(input_data20_conv1,CW[1],3,stride=1,phase=phase)
			input_data20_conv2 = input_data20_conv2 + conv2_20
			print('7'*20)
			print(input_data20_conv2)
		with tf.name_scope('net30_conv2'):
			input_data30_conv2 = tf.layers.conv3d(input_data30_conv1,CW[1],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data30_conv2 = tf.nn.relu(tf.layers.batch_normalization(input_data30_conv2, training=phase))			
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv2_30 = input_data30_conv2
			for i in range(1):
				input_data30_conv2 = convlayer(input_data30_conv1,CW[1],3,stride=1,phase=phase)
			input_data30_conv2 = input_data30_conv2 + conv2_30	

		with tf.name_scope('net45_conv2'):
			input_data45_conv2 = tf.layers.conv3d(input_data45_conv1,CW[1],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data45_conv2 = tf.nn.relu(tf.layers.batch_normalization(input_data45_conv2, training=phase))			
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv2_45 = input_data45_conv2
			for i in range(1):
				input_data45_conv2 = convlayer(input_data45_conv1,CW[1],3,stride=1,phase=phase)
			input_data45_conv2 = input_data45_conv2 + conv2_45

		# with tf.name_scope('net_conv2_jiaocha'):
		# 	input_data20_conv2,input_data30_conv2,input_data45_conv2 = New_lianjie_sup(input_data20_conv2,input_data30_conv2,input_data45_conv2,resize_batch,16,sup_inf,'JC_2')
		with tf.name_scope('Cnet_conv1_jiaocha'):
			input_data20_conv2,input_data30_conv2,input_data45_conv2 = SSB(input_data20_conv2,input_data30_conv2,input_data45_conv2,CW[1],phase=phase)
			conv1 = [input_data20_conv2,input_data30_conv2,input_data45_conv2]
		
		with tf.name_scope('pool2'):
			input_data20_conv2_P = max_pool_2x2(input_data20_conv2)
			print('6'*20)
			print(input_data20_conv2_P)			
			input_data30_conv2_P = max_pool_2x2(input_data30_conv2)
			input_data45_conv2_P = max_pool_2x2(input_data45_conv2)
		
		with tf.name_scope('net20_conv3'):
			input_data20_conv3 = tf.layers.conv3d(input_data20_conv2_P,CW[2],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data20_conv3 = tf.nn.relu(tf.layers.batch_normalization(input_data20_conv3, training=phase))	
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv3_20 = input_data20_conv3
			for i in range(1):
				input_data20_conv3 = convlayer(input_data20_conv2_P,CW[2],3,stride=1,phase=phase)
			input_data20_conv3 = input_data20_conv3 + conv3_20

		with tf.name_scope('net30_conv3'):
			input_data30_conv3 = tf.layers.conv3d(input_data30_conv2_P,CW[2],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data30_conv3 = tf.nn.relu(tf.layers.batch_normalization(input_data30_conv3, training=phase))	
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv3_30 = input_data30_conv3
			for i in range(1):
				input_data30_conv3 = convlayer(input_data30_conv2_P,CW[2],3,stride=1,phase=phase)
			input_data30_conv3 = input_data30_conv3 + conv3_30

		with tf.name_scope('net45_conv3'):
			input_data45_conv3 = tf.layers.conv3d(input_data45_conv2_P,CW[2],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data45_conv3 = tf.nn.relu(tf.layers.batch_normalization(input_data45_conv3, training=phase))	
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv3_45 = input_data45_conv3
			for i in range(1):
				input_data45_conv3 = convlayer(input_data45_conv2_P,CW[2],3,stride=1,phase=phase)
			input_data45_conv3 = input_data45_conv3 + conv3_45


		# with tf.name_scope('net_conv3_jiaocha'):
		# 	input_data20_conv3,input_data30_conv3,input_data45_conv3 = New_lianjie_sup(input_data20_conv3,input_data30_conv3,input_data45_conv3,resize_batch,32,sup_inf,'JC_3')
		with tf.name_scope('Cnet_conv2_jiaocha'):
			input_data20_conv3,input_data30_conv3,input_data45_conv3 = SSB(input_data20_conv3,input_data30_conv3,input_data45_conv3,CW[2],phase=phase)
			conv2 = [input_data20_conv3,input_data30_conv3,input_data45_conv3]

		
		with tf.name_scope('pool3'):
			input_data20_conv3_P = max_pool_2x2(input_data20_conv3)
			print('5'*20)
			print(input_data20_conv2_P)	
			input_data30_conv3_P = max_pool_2x2(input_data30_conv3)
			input_data45_conv3_P = max_pool_2x2(input_data45_conv3)


		with tf.name_scope('net20_conv4'):	
			input_data20_conv4 = tf.layers.conv3d(input_data20_conv3_P,CW[3],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data20_conv4 = tf.nn.relu(tf.layers.batch_normalization(input_data20_conv4, training=phase))		
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv4_20 = input_data20_conv4
			for i in range(1):
				input_data20_conv4 = convlayer(input_data20_conv3_P,CW[3],3,stride=1,phase=phase)
			input_data20_conv4 = input_data20_conv4 + conv4_20
		
		with tf.name_scope('net30_conv4'):	
			input_data30_conv4 = tf.layers.conv3d(input_data30_conv3_P,CW[3],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data30_conv4 = tf.nn.relu(tf.layers.batch_normalization(input_data30_conv4, training=phase))		
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv4_30 = input_data30_conv4
			for i in range(1):
				input_data30_conv4 = convlayer(input_data30_conv3_P,CW[3],3,stride=1,phase=phase)
			input_data30_conv4 = input_data30_conv4 + conv4_30

		with tf.name_scope('net45_conv4'):	
			input_data45_conv4 = tf.layers.conv3d(input_data45_conv3_P,CW[3],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data45_conv4 = tf.nn.relu(tf.layers.batch_normalization(input_data45_conv4, training=phase))		
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv4_45 = input_data45_conv4
			for i in range(1):
				input_data45_conv4 = convlayer(input_data45_conv3_P,CW[3],3,stride=1,phase=phase)
			input_data45_conv4 = input_data45_conv4 + conv4_45


		# with tf.name_scope('net_conv4_jiaocha'):
		# 	conv7_20,conv7_30,conv7_45 = New_lianjie_sup(input_data20_conv4,input_data30_conv4,input_data45_conv4,resize_batch,64,sup_inf,'JC_4')
		with tf.name_scope('Cnet_conv3_jiaocha'):
			input_data20_conv4,input_data30_conv4,input_data45_conv4 = SSB(input_data20_conv4,input_data30_conv4,input_data45_conv4,CW[3],phase=phase)
			conv3 = [input_data20_conv4,input_data30_conv4,input_data45_conv4]
		with tf.name_scope('net20_conv5'):	
			conv5_20 = tf.layers.conv3d(input_data20_conv4, CW[4],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			conv5_20 = tf.nn.relu(tf.layers.batch_normalization(conv5_20, training=phase))
			print('5'*20)
			print(conv5_20)			
		with tf.name_scope('net30_conv5'):	
			conv5_30 = tf.layers.conv3d(input_data30_conv4, CW[4],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			conv5_30 = tf.nn.relu(tf.layers.batch_normalization(conv5_30, training=phase))
		
		with tf.name_scope('net45_conv5'):	
			conv5_45 = tf.layers.conv3d(input_data45_conv4, CW[4],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			conv5_45 = tf.nn.relu(tf.layers.batch_normalization(conv5_45, training=phase))

		with tf.name_scope('Dconv_conv0'):	
			Dconv_BPN_0 =	UCB(conv5_20,CW[4],3,1,phase=phase)
			Dconv_MPN_0 =	UCB(conv5_30,CW[4],3,1,phase=phase)
			Dconv_OPN_0 =	UCB(conv5_45,CW[4],3,1,phase=phase)
			print('#'*20)
			print(Dconv_OPN_0)

		with tf.name_scope('Dconv_conv2'):	
			Dconv_BPN_1 =	UCB(Dconv_BPN_0,CW[3],3,1,phase=phase)
			Dconv_MPN_1 =	UCB(Dconv_MPN_0,CW[3],3,1,phase=phase)
			Dconv_OPN_1 =	UCB(Dconv_OPN_0,CW[3],3,1,phase=phase)
			print('#'*20)
			print(Dconv_OPN_1)

		with tf.name_scope('Dconv_conv3'):	
			Dconv_BPN_2 =	UCB(Dconv_BPN_1,CW[2],3,1,phase=phase)
			Dconv_MPN_2 =	UCB(Dconv_MPN_1,CW[2],3,1,phase=phase)
			Dconv_OPN_2 =	UCB(Dconv_OPN_1,CW[2],3,1,phase=phase)
			print('#'*20)
			print(Dconv_OPN_2)

		with tf.name_scope('conv10'):

			conv13_BPN = tf.layers.conv3d(Dconv_BPN_2, 32,3,strides=1, kernel_regularizer= tf.keras.regularizers.l2(sca),padding='same')
			conv13_BPN = tf.nn.relu(tf.layers.batch_normalization(conv13_BPN, training=phase))
			conv13_MPN = tf.layers.conv3d(Dconv_MPN_2, 32,3,strides=1, kernel_regularizer= tf.keras.regularizers.l2(sca),padding='same')
			conv13_MPN = tf.nn.relu(tf.layers.batch_normalization(conv13_MPN, training=phase))
			conv13_OPN = tf.layers.conv3d(Dconv_OPN_2, 32,3,strides=1, kernel_regularizer= tf.keras.regularizers.l2(sca),padding='same')
			conv13_OPN = tf.nn.relu(tf.layers.batch_normalization(conv13_OPN, training=phase))
			print('#'*20)
			print(conv13_OPN)
			conv13_2_BPN = tf.layers.conv3d(conv13_BPN, 16,4,strides=1,kernel_regularizer= tf.keras.regularizers.l2(sca), padding='valid')
			conv13_2_BPN = tf.nn.relu(tf.layers.batch_normalization(conv13_2_BPN, training=phase))
			conv13_2_MPN = tf.layers.conv3d(conv13_MPN, 16,4,strides=1,kernel_regularizer= tf.keras.regularizers.l2(sca), padding='valid')
			conv13_2_MPN = tf.nn.relu(tf.layers.batch_normalization(conv13_2_MPN, training=phase))
			conv13_2_OPN = tf.layers.conv3d(conv13_OPN, 16,4,strides=1,kernel_regularizer= tf.keras.regularizers.l2(sca), padding='valid')
			conv13_2_OPN = tf.nn.relu(tf.layers.batch_normalization(conv13_2_OPN, training=phase))			
			print('#'*20)
			print(conv13_2_OPN)
		with tf.name_scope('output'):
			output_BPN = tf.layers.conv3d(conv13_2_BPN, n_class,1,strides=1,use_bias=True,kernel_regularizer= tf.keras.regularizers.l2(sca),padding='same')
			output_BPN = tf.nn.sigmoid(output_BPN)
			output_MPN = tf.layers.conv3d(conv13_2_MPN, n_class,1,strides=1,use_bias=True,kernel_regularizer= tf.keras.regularizers.l2(sca),padding='same')
			output_MPN = tf.nn.sigmoid(output_MPN)			
			output_OPN = tf.layers.conv3d(conv13_2_OPN, n_class,1,strides=1,use_bias=True,kernel_regularizer= tf.keras.regularizers.l2(sca),padding='same')
			output_OPN = tf.nn.sigmoid(output_OPN)
			print('@'*20)
			print(output_OPN)
	return  output_BPN, output_MPN, output_OPN


def discriminator(input_data20,input_data30,input_data45,phase=True,reuse=False):
	with tf.variable_scope("discriminator", reuse=reuse):

		with tf.name_scope('Dnet45_BPN_conv1'):
			input_data20_conv0 = tf.layers.conv3d(input_data20,CW[0],3,strides=2,padding='same',kernel_regularizer = tf.keras.regularizers.l2(3*gca))
			input_data20_conv0 = tf.nn.relu(tf.layers.batch_normalization(input_data20_conv0, training=phase))
			input_data20_conv0 = tf.layers.conv3d(input_data20_conv0,CW[0],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data20_conv1 = tf.nn.relu(tf.layers.batch_normalization(input_data20_conv0, training=phase))

		with tf.name_scope('Dnet45_MPN_conv1'):
			input_data30_conv0 = tf.layers.conv3d(input_data30,CW[0],3,strides=2,padding='same',kernel_regularizer = tf.keras.regularizers.l2(3*gca))
			input_data30_conv0 = tf.nn.relu(tf.layers.batch_normalization(input_data30_conv0, training=phase))
			input_data30_conv0 = tf.layers.conv3d(input_data30_conv0,CW[0],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data30_conv1 = tf.nn.relu(tf.layers.batch_normalization(input_data30_conv0, training=phase))		
	
		with tf.name_scope('Dnet45_OPN_conv1'):
			input_data45_conv0 = tf.layers.conv3d(input_data45,CW[0],3,strides=2,padding='same',kernel_regularizer = tf.keras.regularizers.l2(3*gca))
			input_data45_conv0 = tf.nn.relu(tf.layers.batch_normalization(input_data45_conv0, training=phase))
			input_data45_conv0 = tf.layers.conv3d(input_data45_conv0,CW[0],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data45_conv1 = tf.nn.relu(tf.layers.batch_normalization(input_data45_conv0, training=phase))
		
		with tf.name_scope('Dnet20_conv2'):
			input_data20_conv2 = tf.layers.conv3d(input_data20_conv1,CW[1],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data20_conv2 = tf.nn.relu(tf.layers.batch_normalization(input_data20_conv2, training=phase))			
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv2_20 = input_data20_conv2
			for i in range(1):
				input_data20_conv2 = convlayer(input_data20_conv1,CW[1],3,stride=1,phase=phase)
			input_data20_conv2 = input_data20_conv2 + conv2_20

		with tf.name_scope('Dnet30_conv2'):
			input_data30_conv2 = tf.layers.conv3d(input_data30_conv1,CW[1],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data30_conv2 = tf.nn.relu(tf.layers.batch_normalization(input_data30_conv2, training=phase))			
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv2_30 = input_data30_conv2
			for i in range(1):
				input_data30_conv2 = convlayer(input_data30_conv1,CW[1],3,stride=1,phase=phase)
			input_data30_conv2 = input_data30_conv2 + conv2_30	

		with tf.name_scope('Dnet45_conv2'):
			input_data45_conv2 = tf.layers.conv3d(input_data45_conv1,CW[1],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data45_conv2 = tf.nn.relu(tf.layers.batch_normalization(input_data45_conv2, training=phase))			
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv2_45 = input_data45_conv2
			for i in range(1):
				input_data45_conv2 = convlayer(input_data45_conv1,CW[1],3,stride=1,phase=phase)
			input_data45_conv2 = input_data45_conv2 + conv2_45


		with tf.name_scope('Dpool2'):
			input_data20_conv2_P = max_pool_2x2(input_data20_conv2)
			input_data30_conv2_P = max_pool_2x2(input_data30_conv2)
			input_data45_conv2_P = max_pool_2x2(input_data45_conv2)
		
		with tf.name_scope('Dnet20_conv3'):
			input_data20_conv3 = tf.layers.conv3d(input_data20_conv2_P,CW[2],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data20_conv3 = tf.nn.relu(tf.layers.batch_normalization(input_data20_conv3, training=phase))	
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv3_20 = input_data20_conv3
			for i in range(1):
				input_data20_conv3 = convlayer(input_data20_conv2_P,CW[2],3,stride=1,phase=phase)
			input_data20_conv3 = input_data20_conv3 + conv3_20

		with tf.name_scope('Dnet30_conv3'):
			input_data30_conv3 = tf.layers.conv3d(input_data30_conv2_P,CW[2],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data30_conv3 = tf.nn.relu(tf.layers.batch_normalization(input_data30_conv3, training=phase))	
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv3_30 = input_data30_conv3
			for i in range(1):
				input_data30_conv3 = convlayer(input_data30_conv2_P,CW[2],3,stride=1,phase=phase)
			input_data30_conv3 = input_data30_conv3 + conv3_30

		with tf.name_scope('Dnet45_conv3'):
			input_data45_conv3 = tf.layers.conv3d(input_data45_conv2_P,CW[2],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data45_conv3 = tf.nn.relu(tf.layers.batch_normalization(input_data45_conv3, training=phase))	
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv3_45 = input_data45_conv3
			for i in range(1):
				input_data45_conv3 = convlayer(input_data45_conv2_P,CW[2],3,stride=1,phase=phase)
			input_data45_conv3 = input_data45_conv3 + conv3_45

		
		with tf.name_scope('Dpool3'):
			input_data20_conv3_P = max_pool_2x2(input_data20_conv3)
			input_data30_conv3_P = max_pool_2x2(input_data30_conv3)
			input_data45_conv3_P = max_pool_2x2(input_data45_conv3)


		with tf.name_scope('Dnet20_conv4'):	
			input_data20_conv4 = tf.layers.conv3d(input_data20_conv3_P,CW[3],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data20_conv4 = tf.nn.relu(tf.layers.batch_normalization(input_data20_conv4, training=phase))		
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv4_20 = input_data20_conv4
			for i in range(1):
				input_data20_conv4 = convlayer(input_data20_conv3_P,CW[3],3,stride=1,phase=phase)
			input_data20_conv4 = input_data20_conv4 + conv4_20
		
		with tf.name_scope('Dnet30_conv4'):	
			input_data30_conv4 = tf.layers.conv3d(input_data30_conv3_P,CW[3],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data30_conv4 = tf.nn.relu(tf.layers.batch_normalization(input_data30_conv4, training=phase))		
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv4_30 = input_data30_conv4
			for i in range(1):
				input_data30_conv4 = convlayer(input_data30_conv3_P,CW[3],3,stride=1,phase=phase)
			input_data30_conv4 = input_data30_conv4 + conv4_30

		with tf.name_scope('Dnet45_conv4'):	
			input_data45_conv4 = tf.layers.conv3d(input_data45_conv3_P,CW[3],1,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			input_data45_conv4 = tf.nn.relu(tf.layers.batch_normalization(input_data45_conv4, training=phase))		
			#input_data = DropBlock(input_data,dropprob,[3,3],tf.shape(input_data))
			conv4_45 = input_data45_conv4
			for i in range(1):
				input_data45_conv4 = convlayer(input_data45_conv3_P,CW[3],3,stride=1,phase=phase)
			input_data45_conv4 = input_data45_conv4 + conv4_45


		with tf.name_scope('Dnet20_conv5'):	
			conv5_20 = tf.layers.conv3d(input_data20_conv4, CW[4],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			conv5_20 = tf.nn.relu(tf.layers.batch_normalization(conv5_20, training=phase))
		
		with tf.name_scope('Dnet30_conv5'):	
			conv5_30 = tf.layers.conv3d(input_data30_conv4, CW[4],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			conv5_30 = tf.nn.relu(tf.layers.batch_normalization(conv5_30, training=phase))
		
		with tf.name_scope('Dnet45_conv5'):	
			conv5_45 = tf.layers.conv3d(input_data45_conv4, CW[4],3,strides=1,padding='same',kernel_regularizer = tf.keras.regularizers.l2(gca))
			conv5_45 = tf.nn.relu(tf.layers.batch_normalization(conv5_45, training=phase))

		with tf.name_scope('CGMP_45'):
			GMP_45 = tf.layers.conv3d(conv5_45,1,1,strides=1,padding='same')#OPN			
			GMP_45 = tf.reduce_mean(GMP_45, axis=[1,2,3])
		with tf.name_scope('CGMP_30'):
			GMP_30 = tf.layers.conv3d(conv5_30,1,1,strides=1,padding='same')#MPN			
			GMP_30 = tf.reduce_mean(GMP_30, axis=[1,2,3])
		with tf.name_scope('CGMP_20'):
			GMP_20 = tf.layers.conv3d(conv5_20,1,1,strides=1,padding='same')#BPN			
			GMP_20 = tf.reduce_mean(GMP_20, axis=[1,2,3])

	return  GMP_45, GMP_30, GMP_20



def get_cost(pred,label, cost_name):
	#H, W, C = iipp.get_shape().as_list()[1:]

	if cost_name == "dice coefficient":
		smooth = 1e-5
		pred_flat = tf.reshape(pred, [1,-1])
		true_flat = tf.reshape(label, [1,-1])
		intersection = 2 * tf.reduce_sum(pred_flat*true_flat) + smooth
		denominator = tf.reduce_sum(pred_flat) + tf.reduce_sum(true_flat) + smooth
		loss = -tf.reduce_mean(intersection / denominator)
	if cost_name == "pixelwise_cross entroy":
		flat_logit = pred
		flat_label = label
		lo = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(logits=flat_logit, labels=flat_label))
		loss = lo
	if cost_name == "mse":
		label = tf.cast(label,tf.float32)
		loss = tf.reduce_mean(tf.squared_difference(pred,label),axis=[1,2])
	
	if cost_name == "focal loss":
		pred = tf.nn.softmax(pred)
		gamma = 2
		#alpha = softmax([2.13,4.35,3.32])
		#alpha = softmax([1.3,1.1,0.8,1.1,2,2])
		alpha = np.array([0.2,0.2,0.3,0.3])
		focal_loss = - tf.reduce_sum(alpha * label * tf.pow(1-pred, gamma) * tf.log(pred), axis=1)
		loss = tf.reduce_mean(focal_loss)*4
	
	if cost_name == "WCE":
		pred = tf.nn.softmax(pred)
		alpha = np.array([0.2,0.2,0.3,0.3])
		focal_loss = - tf.reduce_sum(alpha * label * tf.log(pred), axis=1)
		loss = tf.reduce_mean(focal_loss)

	return loss


def gradient_penalty(discriminator, batch_x, fake_image,batchsz):
	#梯度惩罚项计算函数


	#每个样本均随机采样t,用于插值
	t = tf.random.uniform([batchsz,1])
	#自动扩展为x的形状:[b,1,1,1] => [b,h,w,c]
	t = tf.broadcast_to(t, batch_x.shape)
	#在真假图片之间作线性插值
	interplate = t * batch_x + (1-t) * fake_image
	#在梯度环境中计算 D 对插值样本的梯度
	with tf.GradientTape() as tape:
		tape.watch([interplate])
		d_interplate_logits = discriminator(interplate)

	grads = tape.gradient(d_interplate_logits, interplate)

	#计算每个样本的梯度的范数:[b,h,w,c] => [b,-1]
	grads = tf.reshape(grads, [grads.shape[0],-1])
	gp = tf.norm(grads,axis=1)
	#计算梯度惩罚项
	gp = tf.reduce_mean((gp-1.)**2)

	return gp



def train():
	iteration = 0
	with tf.device('/cpu:0'):
		train45_x_1,train30_x_1,train20_x_1,train_y,train_dia = read_tfrecord(train_filenames,batch_size)
		valid45_x_1,valid30_x_1,valid20_x_1,valid_y,valid_dia = test_tfrecord(test_filenames,1)
	

	X_BPN,X_MPN,X_OPN = generator(train20_x_1,train30_x_1,train45_x_1,1,phase = True,reuse=False)
	T_BPN,T_MPN,T_OPN = generator(valid20_x_1,valid30_x_1,valid45_x_1,1,phase = False,reuse=True)
	
	
	#mse_GR = tf.reduce_mean(tf.abs(G_out_mean-real_mean))#L1距离
	l2_loss_G = tf.losses.get_regularization_loss(scope='generator')
	mse_GR_BPN = tf.reduce_mean(tf.square(X_BPN-train45_x_1))#L2距离
	mse_GR_MPN = tf.reduce_mean(tf.square(X_MPN-train45_x_1))#L2距离
	mse_GR_OPN = tf.reduce_mean(tf.square(X_OPN-train45_x_1))#L2距离

	train_loss = mse_GR_BPN + mse_GR_MPN + mse_GR_OPN + l2_loss_G 


	D_output_real_45,D_output_real_30,D_output_real_20 = discriminator(X_BPN,X_MPN,X_OPN,phase=True,reuse=False)
	D_output_fake_45,D_output_fake_30,D_output_fake_20 = discriminator(train20_x_1,train30_x_1,train45_x_1,phase=True,reuse=True)	
	eps = tf.random_uniform([batch_size, 1], minval=0., maxval=1.) #eps是U[0,1]的随机数
	eps = tf.reshape(eps,[4,1,1,1,1])
	differences_OPN =  train45_x_1-X_OPN
	interpolates_OPN = X_OPN + (eps * differences_OPN)

	differences_MPN =  train30_x_1-X_MPN
	interpolates_MPN = X_MPN + (eps * differences_MPN)

	differences_BPN =  train20_x_1-X_BPN
	interpolates_BPN = X_BPN + (eps * differences_BPN)		
	grad = tf.gradients(discriminator(interpolates_BPN,interpolates_MPN,interpolates_OPN,phase=True,reuse=True), [interpolates_BPN,interpolates_MPN,interpolates_OPN])[0] #求梯度
	slopes = tf.sqrt(tf.reduce_sum(tf.square(grad), reduction_indices=[1]))
	gradient_penalty = tf.reduce_mean((slopes - 1.) ** 2)
	grad_pen = 10 * gradient_penalty
	D_loss_45 = tf.reduce_mean(D_output_real_45-D_output_fake_45)
	G_loss_45 = tf.reduce_mean(D_output_fake_45) 
	D_loss_30 = tf.reduce_mean(D_output_real_30-D_output_fake_30)
	G_loss_30 = tf.reduce_mean(D_output_fake_30)
	D_loss_20 = tf.reduce_mean(D_output_real_20-D_output_fake_20)
	G_loss_20 = tf.reduce_mean(D_output_fake_20)

	G_loss = G_loss_45 + G_loss_30 + G_loss_20 + train_loss
	D_loss = D_loss_45 + D_loss_30 + D_loss_20 + grad_pen

	train_vars = tf.trainable_variables()

	# generator中的tensor
	g_vars = [var for var in train_vars if var.name.startswith("generator")]
	d_vars = [var for var in train_vars if var.name.startswith("discriminator")]

	pv_BPN = T_BPN[0,:,:,:,0]
	#lab_BPN = train45_x_1[:,:,:,:,0]
	pv_MPN = T_MPN[0,:,:,:,0]
	#lab_MPN = train45_x_1[:,:,:,:,0]
	pv_OPN = T_OPN[0,:,:,:,0]
	lab_OPN = valid45_x_1[0,:,:,:,0]
	In_MPN = valid30_x_1[0,:,:,:,0]
	In_BPN = valid20_x_1[0,:,:,:,0]

	global_step = tf.Variable(0, name='global_step', trainable=False)
	update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
	with tf.control_dependencies(update_ops):
		G_optimizer = tf.train.AdamOptimizer(G_learning_rate)
		G_opt = G_optimizer.minimize(G_loss,global_step=global_step, var_list=g_vars)
		D_optimizer = tf.train.AdamOptimizer(D_learning_rate)
		D_opt = D_optimizer.minimize(D_loss,global_step=global_step, var_list=d_vars)	

	#saver = tf.train.Saver()
	best_ckpt_saver = checkmate.BestCheckpointSaver(save_dir=train_dir,num_to_keep=3,maximize=True)
	gpu_options = tf.GPUOptions(allow_growth=True)
	sess = tf.Session(config=tf.ConfigProto(log_device_placement=False,allow_soft_placement=True, gpu_options=gpu_options))
	sess.run(tf.local_variables_initializer())
	sess.run(tf.global_variables_initializer())

	#best_ckpt_saver.restore(sess,'E:/CT/All_CT/2017-2020_new4class/GAN_log/best.ckpt-121128')
	coord = tf.train.Coordinator()
	threads = tf.train.start_queue_runners(sess=sess, coord=coord)
	writer = tf.summary.FileWriter(train_dir,tf.get_default_graph())
	writer.close()


	try:	
		while not coord.should_stop():
			iteration = iteration+1
			
			print('开始训练第'+str(iteration)+'次:')
			total_batch = int(train_num/batch_size+1)

			for step in tqdm(range(total_batch),ascii=True): 
				for step_g in range(2):
					sess.run(G_opt)
				sess.run(D_opt)

			print('验证测试集:')		
			test_pre_BPN = []
			test_pre_MPN = []
			test_pre_OPN = []

			test_lab_OPN = []
			test_lab_MPN = []
			test_lab_BPN = []
			
			mse_test_BPN = []  
			mse_test_MPN = []  
			mse_test_OPN = []            
			
			for t in tqdm(range(len(test_filenames)),ascii=True):
				prvv_BPN,prvv_MPN,prvv_OPN,val_y_OPN,val_y_MPN,val_y_BPN = sess.run([pv_BPN,pv_MPN,pv_OPN,lab_OPN,In_MPN,In_BPN])
				mse_test_BPN.append(np.mean(np.square(prvv_BPN-val_y_OPN)))
				mse_test_MPN.append(np.mean(np.square(prvv_MPN-val_y_OPN)))
				mse_test_OPN.append(np.mean(np.square(prvv_OPN-val_y_OPN)))

				test_pre_BPN.append(prvv_BPN)
				#test_lab_BPN.append(val_y_BPN)
				test_pre_MPN.append(prvv_MPN)
				#test_lab_MPN.append(val_y_MPN)
				test_pre_OPN.append(prvv_OPN)
				test_lab_OPN.append(val_y_OPN)
				test_lab_MPN.append(val_y_MPN)
				test_lab_BPN.append(val_y_BPN)

			mauc_BPN = np.mean(mse_test_BPN)
			mauc_MPN = np.mean(mse_test_MPN)
			mauc_OPN = np.mean(mse_test_OPN)


			print({"iteration": iteration,"MSE_BPN": mauc_BPN,"MSE_MPN": mauc_MPN,"MSE_OPN": mauc_OPN})
			#print({"x":validx_min,"y":validy_min})
			best_ckpt_saver.handle(-(mauc_BPN+mauc_MPN+mauc_OPN), sess, global_step)
			print("Model saved in file: %s" % train_dir)
         
			np.save(train_dir+'/'+str(iteration)+'_test_BPN.npy',np.array(test_pre_BPN))  
			#np.save(train_dir+'/test_BPN.npy',np.array(test_lab_BPN))  
			np.save(train_dir+'/'+str(iteration)+'_test_MPN.npy',np.array(test_pre_MPN))  
			#np.save(train_dir+'/test_MPN.npy',np.array(test_lab_MPN)) 
			np.save(train_dir+'/'+str(iteration)+'_test_OPN.npy',np.array(test_pre_OPN))  
			np.save(train_dir+'/'+str(iteration)+'_Lab_OPN.npy',np.array(test_lab_OPN)) 
			np.save(train_dir+'/'+str(iteration)+'_Lab_MPN.npy',np.array(test_lab_MPN)) 
			np.save(train_dir+'/'+str(iteration)+'_Lab_BPN.npy',np.array(test_lab_BPN)) 

			#检查是否有增加节点的操作
			sess.graph.finalize()

	except tf.errors.OutOfRangeError:
		print('Done training -- epoch limit reached')
	finally:
		coord.request_stop()
		coord.join(threads)
	sess.close()



train()

def test(model_path , batch):
	#batch_noise = tf.placeholder(tf.float32, [None, 40,40,40,1], name='noise_img')
	valid45_x_1,valid30_x_1,valid20_x_1,valid_y,valid_dia = test_tfrecord(train_filenames,batch)
	#batch_noise_img = np.random.uniform(-1, 1, size=(batch, 5,5,5,1)).astype('float32')
	Cv1,Cv2,Cv3,Cv4,G_output_valid = generator(valid20_x_1,valid30_x_1,valid45_x_1,valid_dia,512,1,phase = False,reuse=True)
	prev_class,all_lianjie_prev = Classtor1(valid20_x_1,valid30_x_1,valid45_x_1,Cv1,Cv2,Cv3,Cv4,valid_dia,4,1,phase = False,reuse=True)
	#G_output= generator(valid20_x_1,valid30_x_1,valid45_x_1,valid_dia,512,0,1,phase = False)
	pv = tf.nn.softmax(prev_class[0])
	valid_y = tf.one_hot(valid_y,4)[0]


	saver = tf.train.Saver()
	sess = tf.Session()
	coord = tf.train.Coordinator()
	threads = tf.train.start_queue_runners(sess=sess, coord=coord)
	#sess.run(tf.global_variables_initializer())
	#sess.run(tf.local_variables_initializer())
	print('................restoring model..............')
	saver.restore(sess, model_path)
	print('................restored ..............')
	
	test_pre = []
	test_lab = []

	for t in tqdm(range(len(test_filenames)),ascii=True):
		#prvv,val_y,T,W,G,imag,labb,sam = sess.run([pv,lab,T1,w1,g1,X,label,sam_soft])
		prvv,val_y = sess.run([pv,valid_y])
		
		test_pre.append(prvv)
		test_lab.append(val_y)

	#np.save('E:/CT/All_CT/2017-2020_new4class//GAN_result/test_pred.npy',test_pre)
	#np.save('E:/CT/All_CT/2017-2020_new4class//GAN_result/test_lab.npy',test_lab)
	test_p = pd.DataFrame(test_pre)
	test_p.to_csv(train_result+'test_predictions.csv')
	test_l = pd.DataFrame(test_lab)
	test_l.to_csv(train_result+'test_labels.csv')

#test('E:/CT/All_CT/2017-2020_new4class/GAN_log/best.ckpt-3648' , 1)


