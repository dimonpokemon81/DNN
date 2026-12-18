
%
% Helper functions to syn with phyton DNN
%
% [ tested only on: R2017b ]
%

classdef DNNF
    methods(Static)
        
        function [ret] = isArr(x)
            [rows, cols] = size(x);
            ret = (iscell(x) || rows>1 || cols>1);
        end
        
        function [s] = arrToStr(arr)
            
            s = "[";
            [rows, cols] = size(arr);
            
            for r = 1:rows
                for c = 1:cols
                    idx = arr(r, c);
                    if DNNF.isArr(idx)
                        cur = DNNF.arrToStr(idx{1});
                    else
                        cur = num2str(idx,17); % [ 17-> float64 max ]
                    end
                    s = s + cur;
                    if c~=cols
                        s = s + ",";
                    end
                end
                if r~=rows
                    s = s + ";";
                end
            end
            s = s + "]";
        end
        
        function cellToStr(cell)
            
        end
        
        function net = exportToDNN(fname,net,Q)
            %
            % Export to DNN network
            %
            % fname: where to write
            % net:   target network
            %
            % Returns updated 'net' with locked divideind indices
            %
            
            fid = fopen(fname, 'w'); 
            
            % short
            out = DNNF.arrToStr([ net.numInputs,net.numLayers,...
                net.numOutputs]);
            fprintf(fid,'%s\n',out);
            
            % connections
            out = DNNF.arrToStr(net.biasConnect);
            fprintf(fid,'%s\n',out); 
            out = DNNF.arrToStr(net.inputConnect);
            fprintf(fid,'%s\n',out); 
            out = DNNF.arrToStr(net.layerConnect);
            fprintf(fid,'%s\n',out);
            out = DNNF.arrToStr(net.outputConnect);
            fprintf(fid,'%s\n',out);
            
            % inputs
            a = zeros(numel(net.inputs,1));
            for k = 1:numel(net.inputs)
                cur = net.inputs{k};
                a(k,1)=cur.size;
            end
            out = DNNF.arrToStr(a);
            fprintf(fid,'%s\n',out);
            
            % layers
            s = "[";
            for k = 1:numel(net.layers)
                cur = net.layers{k};
                s = s + num2str(cur.size);
                s = s + ",";
                s = s + cur.transferFcn;
                if k~=numel(net.layers)
                 s = s + ";";
                end
            end
            s = s + "]";
            fprintf(fid,'%s\n',s);
            
            % inputWeights
            [rows, cols] = size(net.inputWeights);
            s = "[";
            for r = 1:rows
                for c = 1:cols
                    idx = net.inputWeights(r, c);
                    idx = idx{1};
                    if numel(idx)== 0
                        s = s + "[]";
                    else
                        s = s + DNNF.arrToStr(idx.delays);
                    end
                    if c~=cols
                        s = s + ",";
                    end
                 end
                 if r~=rows
                    s = s + ";";
                 end
            end
            s = s + "]";
            fprintf(fid,'%s\n',s);
            
            % layerWeights
            [rows, cols] = size(net.layerWeights);
            s = "[";
            for r = 1:rows
                for c = 1:cols
                    idx = net.layerWeights(r, c);
                    idx = idx{1};
                    if numel(idx)== 0
                        s = s + "[]";
                    else
                        s = s + DNNF.arrToStr(idx.delays);
                    end
                    if c~=cols
                        s = s + ",";
                    end
                 end
                 if r~=rows
                    s = s + ";";
                 end
            end
            s = s + "]";
            fprintf(fid,'%s\n',s);
            
            % IW
            out = DNNF.arrToStr(net.IW);
            fprintf(fid,'%s\n',out); 
           
            % LW
            out = DNNF.arrToStr(net.LW);
            fprintf(fid,'%s\n',out); 
            
            % bias
            out = DNNF.arrToStr(net.b);
            fprintf(fid,'%s\n',out); 

            % actual dataDivRat: [trainRatio, testRatio, valRatio]
            try
                divRat = [net.divideParam.trainRatio, ...
                          net.divideParam.testRatio, ...
                          net.divideParam.valRatio];
                fprintf(fid,'%s\n', DNNF.arrToStr(divRat));
            catch
                fprintf(fid,'[]\n');
            end

            % exact indices before train
            if nargin >= 3 && ~isempty(Q) && Q > 0 && ~isempty(net.divideFcn)
                [trainInd, valInd, testInd] = feval(net.divideFcn, Q, net.divideParam);
                fprintf(fid,'%s\n', DNNF.arrToStr(trainInd));
                fprintf(fid,'%s\n', DNNF.arrToStr(testInd));
                fprintf(fid,'%s\n', DNNF.arrToStr(valInd));

                % Lock indices in net so subsequent train() uses the exact same split
                net.divideFcn = 'divideind';
                net.divideParam.trainInd = trainInd;
                net.divideParam.valInd   = valInd;
                net.divideParam.testInd  = testInd;
            else
                fprintf(fid,'[]\n[]\n[]\n');
            end
           
            fclose(fid);
            
        end
    end
end
