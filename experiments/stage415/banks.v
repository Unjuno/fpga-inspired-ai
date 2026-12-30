// Six independent circular FIFOs. D must be a power of two.
module window #(parameter D=2)(
    input clk,input reset,input push,input [9:0] item,output ready,
    output issue,output [9:0] picked,input done,input [2:0] retired);
localparam P=D==1 ? 1 : $clog2(D);
reg [5:0] busy;
reg [2:0] turn;
wire [5:0] eligible,space;
wire [6:0] front[0:5];
wire [2:0] incoming=item[2:0];
wire [5:0] upper=eligible & (6'b111111 << turn);
wire [5:0] candidates=|upper ? upper : eligible;
wire [2:0] winner=candidates[0] ? 0 : candidates[1] ? 1 :
                  candidates[2] ? 2 : candidates[3] ? 3 : candidates[4] ? 4 : 5;
assign issue=|eligible;
assign picked={front[winner],winner};
assign ready=space[incoming];
always @(posedge clk) begin
    if(reset) begin
        busy<=0; turn<=0;
    end else begin
        if(done) busy[retired]<=0;
        if(issue) begin
            busy[winner]<=1;
            turn<=winner==5 ? 0 : winner+1'b1;
        end
    end
end
genvar k;
generate for(k=0;k<6;k=k+1) begin: fifo
    reg [6:0] ids[0:D-1];
    reg [P-1:0] head,tail;
    reg [P:0] used;
    wire pop=issue && winner==k;
    wire add=push && incoming==k && space[k];
    assign eligible[k]=used!=0 && !busy[k];
    assign space[k]=used<D || pop;
    assign front[k]=ids[head];
    always @(posedge clk) begin
        if(reset) begin
            used<=0; head<=0; tail<=0;
        end else begin
            used<=used+add-pop;
            if(add) begin
                ids[tail]<=item[9:3];
                tail<=D==1 ? 0 : tail+1'b1;
            end
            if(pop) head<=D==1 ? 0 : head+1'b1;
        end
    end
end endgenerate
endmodule
