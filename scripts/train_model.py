modelName = 'speechBaseline4'

args = {}
args['outputDir'] = '/LEO_X/Documents/AAll/AProjects/UCLA_NSP/data/baseline_logs/' + modelName
args['datasetPath'] = '/LEO_X/Documents/AAll/AProjects/UCLA_NSP/data/ptDecoder_ctc'
args['seqLen'] = 150
args['maxTimeSeriesLen'] = 1200
args['batchSize'] = 128
args['lrStart'] = 0.05 # 0.05
args['lrEnd'] = 0.02 # 0.002
args['nUnits'] = 256 #256
args['nBatch'] = 20001 #10001
args['dropout'] = 0.2 #!0.2
args['nLayers'] = 5
args['seed'] = 0
args['nClasses'] = 40
args['nInputFeatures'] = 256
args['whiteNoiseSD'] = 0.8
args['constantOffsetSD'] = 0.2
args['gaussianSmoothWidth'] = 2.0
args['strideLen'] = 4
args['kernelLen'] = 32
args['bidirectional'] = False
args['l2_decay'] = 1e-5
args['labelSmoothing'] = False
args['gradClip'] = 5.0
args['warmupBatches'] = 500
args['normalization'] = True
args['patience'] = 20
args['adamWDecay'] = 0 #!0.001
args['timeMasking'] = True
args['timeMaskingLength'] = 20
args['timeMaskingNum'] = 2
args['featureMasking'] = True
args['beamWidth'] = 0
args['mixup'] = False
from neural_decoder.neural_decoder_trainer import trainModel

trainModel(args)