// One bounded long inference per server, independent of the HTTP event loop.
'use strict'
const {parentPort,workerData}=require('node:worker_threads')
const {answer}=require('./engine')
const result=answer(workerData.q,[],'raw',workerData.stream?text=>parentPort.postMessage({text}):undefined)
parentPort.postMessage({result})
