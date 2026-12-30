// R=1. Flow zero grows from the left, flow one from the right.
// Each outside slot is always the head of its own nonempty flow.
module dispatch #(parameter POLICY=0)(
    input clk,input reset,input [1:0] req,input [9:0] id0,input [9:0] id1,
    input service,output [1:0] grant,output issue,output [9:0] job);
reg [8:0] data[0:7];
reg [2:0] n0,n1;
reg [3:0] total;
reg admit,turn,pick;
wire direct=(n0==0) || (turn && n1!=0);
wire run=POLICY==0 ? direct : pick;
assign issue=!reset && service && total!=0;
wire pop0=issue && !run;
wire pop1=issue && run;
wire room=!reset && (total!=8 || issue);
wire a0=room && req[0] && (n0!=7 || pop0);
wire a1=room && req[1] && (n1!=7 || pop1);
assign grant[0]=a0 && (!a1 || !admit);
assign grant[1]=a1 && (!a0 || admit);
assign job=issue ? {run,run ? data[7] : data[0]} : 0;
wire [2:0] left=n0-pop0;
wire [2:0] right=n1-pop1;
wire have0=left!=0 || grant[0];
wire have1=right!=0 || grant[1];
wire next_turn=issue ? !run : turn;
integer i;
always @(posedge clk) begin
    if(reset) begin
        n0<=0; n1<=0; total<=0; admit<=0; turn<=0; pick<=0;
    end else begin
        n0<=left+grant[0];
        n1<=right+grant[1];
        total<=total-issue+(|grant);
        turn<=next_turn;
        if(POLICY==1 || issue || total==0)
            pick<=!have0 || (next_turn && have1);
        for(i=0;i<7;i=i+1) begin
            if(pop0 && i<left) data[i]<=data[i+1];
            if(pop1 && i<right) data[7-i]<=data[6-i];
        end
        if(grant[0]) data[left]<=id0[8:0];
        if(grant[1]) data[7-right]<=id1[8:0];
        if(|grant) admit<=grant[0];
    end
end
endmodule
