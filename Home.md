# how to get the hidden layer output of keras layers
  ## This is my model
    `sequence_input = Input(shape=(MAX_SEQUENCE_LENGTH,),dtype='int32')`

    `embedded_sequences = embeddings_layer(sequence_input)`

    `l_gru = Bidirectional(GRU(100,return_sequences=True))(embedded_sequences)`

    `word_level_preds = TimeDistributed(Dense(8,activation='softmax'))(l_gru)`

    `model = Model(sequence_input, word_level_preds)`

    `print(model.summary())`

    ### an example to get the output of layer2 given data X_train[0]

    `l_gru_f = K.function([model.layers[0].input], [model.layers[2].output])`

    `rnns = l_gru_f([np.reshape(X_train[0])])`

    ### the type of rnns is list, means you can use numpy techniques to deal with it

# how to deal with a tensor produced by a keras layer

 ## This is again my model
   `sequence_input = Input(shape=(MAX_SEQUENCE_LENGTH,),dtype='int32')`

    `embedded_sequences = embeddings_layer(sequence_input)`

    `l_gru = Bidirectional(GRU(100,return_sequences=True))(embedded_sequences)`

    `word_level_preds = TimeDistributed(Dense(8,activation='softmax'))(l_gru)`

    `print(type(word_level_preds),word_level_preds)`

    `word_preds = Lambda(lambda x: K.mean(x,axis=1))(word_level_preds)`

    `#word_preds = K.mean(word_level_preds,axis=1)`

    `#word_preds = meanLayer(8)(word_level_preds)`

    `print(type(word_preds))`

    `#print(type(word_level_preds))`

    `model = Model(sequence_input, word_preds)`

  ### as you can see 
     1. first I want to use K.mean(word_level_preds,axis=1) directly to get the average value of word_level_preds 
      which is a keras Tensor. However an error arose:  TypeError: Output tensors to a Model must be Keras tensors. 
      Found: Tensor('Mean 0',(?,8))
     2. I dig in github and found lambda layer may help, so I wrote one: word_preds = Lambda(lambda x: K.mean(x,axis=1))(word_level_preds),it works!
     3. Also you can define a custom layer to tackle this problem
     `class meanLayer(Layer):`
	     `def __init__(self,output_dim,**kwargs):`
		     `self.output_dim = output_dim`
		     `super(meanLayer, self).__init__(**kwargs)`

	     `def build(self,input_shape):`
		     `super(meanLayer, self).build(input_shape)`

	     `def call(self,x):`
		     `return K.mean(x,axis=1)`

	     `def compute_output_shape(self,input_shape):`
		     `return(input_shape[0],self.output_dim)`
     and use like(`word_preds = meanLayer(8)(word_level_preds)`)





