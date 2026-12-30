// One outstanding decision. Hold ctx stable until commit.
// Each context uses a four-bit visit phase and three 20-bit latency estimates.
module history #(parameter N=6)(
    input clk, input reset, input [2:0] ctx, input commit,
    input [19:0] sample_us, output [1:0] arm, output probe);
reg [3:0] phase [0:N-1];
reg warm [0:N-1];
reg [19:0] t0 [0:N-1], t1 [0:N-1], t2 [0:N-1];
wire [2:0] idx = N==1 ? 0 : ctx;
wire [19:0] a=t0[idx], b=t1[idx], c=t2[idx];
wire [1:0] best = a<=b && a<=c ? 0 : b<=c ? 1 : 2;
assign probe=phase[idx]<3;
assign arm=probe ? phase[idx][1:0] : best;
wire [19:0] old=arm==0 ? a : arm==1 ? b : c;
wire [20:0] total={1'b0,old}+{1'b0,sample_us};
wire [19:0] value=warm[idx] ? total[20:1] : sample_us;
integer i;
always @(posedge clk) begin
    if(reset) begin
        for(i=0;i<N;i=i+1) begin
            phase[i]<=0;
            warm[i]<=0;
            t0[i]<=0;
            t1[i]<=0;
            t2[i]<=0;
        end
    end else if(commit) begin
        phase[idx]<=phase[idx]+1'b1;
        if(phase[idx]==2) warm[idx]<=1;
        case (arm)
            0: t0[idx]<=value;
            1: t1[idx]<=value;
            2: t2[idx]<=value;
        endcase
    end
end
endmodule
